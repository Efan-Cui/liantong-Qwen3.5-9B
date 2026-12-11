"""Serve the Qwen3.5 quantized model on Ascend NPU with 32GB-safe batching, SSE, and metrics."""

import argparse
import asyncio
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Request as APIRequest, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'test'))
sys.path.insert(0, str(PROJECT_ROOT / 'tools'))

from serve.monitor_inference import parse_npu_smi_output

VIDEO_EXTENSIONS = ('.mp4', '.mov', '.mkv', '.avi', '.webm')
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.webp')
HISTOGRAM_BUCKETS = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0)

MEMORY_PROFILES = {
    '32g': {
        'max_batch_size': 64,
        'max_image_batch_size': 64,
        'max_video_batch_size': 16,
        'batch_buckets': '1,2,4,8,16,32,48,64',
        'max_cached_graphs': 8,
        'max_graph_cache_gb': 11.0,
        'vision_chunk_tokens': 16384,
        'max_batch_tokens': 65536,
    },
    '64g': {
        'max_batch_size': 96,
        'max_image_batch_size': 96,
        'max_video_batch_size': 32,
        'batch_buckets': '1,2,4,8,16,32,48,64,96',
        'max_cached_graphs': 10,
        'max_graph_cache_gb': 20.0,
        'vision_chunk_tokens': 24576,
        'max_batch_tokens': 98304,
    },
}


class BeijingFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        beijing = timezone(timedelta(hours=8), name='Beijing')
        local_time = datetime.fromtimestamp(record.created, beijing)
        return local_time.strftime(datefmt or '%Y-%m-%d %H:%M:%S')


BEIJING_TZ = timezone(timedelta(hours=8), name='Beijing')


def beijing_now() -> datetime:
    return datetime.now(BEIJING_TZ)


def sanitize_filename(name: str, fallback: str = 'upload') -> str:
    base = Path(name or '').name
    cleaned = re.sub(r'[^A-Za-z0-9._\-\u4e00-\u9fff]+', '_', base).strip('._')
    return cleaned[:120] or fallback


class DailyArchiver:
    """Thread-safe daily archiver for QA logs, batch summaries, and uploaded media."""

    def __init__(self, root_dir: Path | None):
        self.root_dir = Path(root_dir) if root_dir else None
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.root_dir is not None

    def _day_dir(self, now: datetime | None = None) -> Path:
        dt = now or beijing_now()
        day_dir = self.root_dir / dt.strftime('%Y-%m-%d')
        day_dir.mkdir(parents=True, exist_ok=True)
        return day_dir

    def allocate_media_path(self, original_filename: str, suffix: str, request_id: str) -> Path:
        now = beijing_now()
        media_dir = self._day_dir(now) / 'media'
        media_dir.mkdir(parents=True, exist_ok=True)
        safe = sanitize_filename(original_filename, fallback=f'upload{suffix}')
        if not safe.lower().endswith(suffix.lower()):
            safe = f'{safe}{suffix}'
        return media_dir / f'{now.strftime("%H%M%S")}_{request_id}_{safe}'

    def save_media_bytes(self, data: bytes, original_filename: str, suffix: str, request_id: str) -> str | None:
        if not self.enabled:
            return None
        try:
            target = self.allocate_media_path(original_filename, suffix, request_id)
            target.write_bytes(data)
            return str(target)
        except OSError as exc:
            api_logger.warning('Failed to archive uploaded media %s: %s', original_filename, exc)
            return None

    def append_jsonl(self, filename: str, record: dict):
        if not self.enabled:
            return
        try:
            now = beijing_now()
            payload = {'timestamp': now.isoformat(timespec='seconds'), **record}
            line = json.dumps(payload, ensure_ascii=False) + '\n'
            with self._lock:
                target = self._day_dir(now) / filename
                with target.open('a', encoding='utf-8') as handle:
                    handle.write(line)
        except OSError as exc:
            api_logger.warning('Failed to append archive log %s: %s', filename, exc)


def extract_prompt_text(messages: list[dict]) -> str:
    parts = []
    for msg in messages or []:
        if msg.get('role') != 'user':
            continue
        content = msg.get('content', '')
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get('type') == 'text':
                    parts.append(str(item.get('text', '')))
    return '\n'.join(p for p in parts if p)


api_logger = logging.getLogger('inference_api')
if not api_logger.handlers:
    log_handler = logging.StreamHandler()
    log_handler.setFormatter(BeijingFormatter('[%(asctime)s] %(levelname)s %(message)s'))
    api_logger.addHandler(log_handler)
    api_logger.setLevel(logging.INFO)
    api_logger.propagate = False


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[dict]
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    stream: bool = False


class MediaRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)

    prompt: str = Field(min_length=1)
    image_path: str | None = Field(default=None, min_length=1)
    video_path: str | None = Field(default=None, min_length=1)
    max_tokens: int | None = Field(default=None, ge=1)


class FirstTokenRecorder:
    """Record the first generated-token callback from Transformers generation."""

    def __init__(self, callback):
        self.callback = callback
        self.put_count = 0

    def put(self, value):
        self.put_count += 1
        if self.put_count == 2:
            self.callback(time.perf_counter())

    def end(self):
        pass


class LatencyHistogram:
    """Lightweight Prometheus histogram without external client dependencies."""

    def __init__(self, buckets=HISTOGRAM_BUCKETS):
        self.buckets = tuple(buckets)
        self.counts = [0] * (len(self.buckets) + 1)
        self.total = 0.0
        self.count = 0

    def observe(self, value: float):
        v = max(0.0, float(value))
        self.total += v
        self.count += 1
        for idx, bound in enumerate(self.buckets):
            if v <= bound:
                self.counts[idx] += 1
        self.counts[-1] += 1

    def render(self, name: str, help_text: str) -> list[str]:
        lines = [f'# HELP {name} {help_text}', f'# TYPE {name} histogram']
        for idx, bound in enumerate(self.buckets):
            lines.append(f'{name}_bucket{{le="{bound}"}} {self.counts[idx]}')
        lines.append(f'{name}_bucket{{le="+Inf"}} {self.counts[-1]}')
        lines.append(f'{name}_sum {self.total:.6f}')
        lines.append(f'{name}_count {self.count}')
        return lines


def parse_batch_buckets(spec: str | tuple[int, ...] | list[int] | None) -> tuple[int, ...] | None:
    if not spec:
        return None
    if isinstance(spec, (tuple, list)):
        values = [int(v) for v in spec if int(v) > 0]
    else:
        values = [int(part.strip()) for part in str(spec).split(',') if part.strip()]
    return tuple(sorted(set(v for v in values if v > 0))) or None


def resolve_media_path(raw_path: str, media_root: Path) -> Path:
    root = media_root.resolve()
    candidate = Path(raw_path)
    path = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('Media file must exist within the configured media directory')
    return path


def load_image(source):
    from PIL import Image

    try:
        with Image.open(source) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError('Image exceeds the 40 megapixel limit')
            return image.convert('RGB')
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Cannot decode the image') from exc


def generation_key(payload, default_max_tokens):
    return (
        int(payload.get('max_tokens') or default_max_tokens),
        float(payload.get('temperature') or 0.0),
        float(payload.get('top_p') or 1.0),
    )


def merge_inputs(features, pad_token_id):
    import torch
    from transformers import BatchFeature

    if len(features) == 1:
        return features[0]
    max_length = max(feature['input_ids'].shape[1] for feature in features)
    batch_size = len(features)
    merged = {}
    for key in set().union(*(feature.keys() for feature in features)):
        values = [feature[key] for feature in features if key in feature]
        if key in ('input_ids', 'attention_mask', 'mm_token_type_ids') and len(values) == batch_size:
            fill = pad_token_id if key == 'input_ids' else 0
            rows = []
            for feature in features:
                row = feature[key][0]
                padding = max_length - row.shape[0]
                rows.append(torch.nn.functional.pad(row, (padding, 0), value=fill))
            merged[key] = torch.stack(rows)
        elif all(torch.is_tensor(value) for value in values):
            merged[key] = torch.stack(values) if values[0].ndim == 0 else torch.cat(values, dim=0)
        elif len(values) == batch_size:
            merged[key] = values
    return BatchFeature(merged)


def split_group_by_budget(group, max_items, max_batch_tokens, default_max_tokens):
    """Split a homogeneous request group into memory-safe micro-batches."""
    batches = []
    current = []
    current_max_prompt = 0
    for item in group:
        prompt_len = int(item.get('prompt_tokens', 0))
        gen_limit = generation_key(item.get('payload') or {}, default_max_tokens)[0]
        candidate_count = len(current) + 1
        candidate_max_prompt = max(current_max_prompt, prompt_len)
        estimated_tokens = candidate_count * (candidate_max_prompt + gen_limit)
        if current and (candidate_count > max_items or (max_batch_tokens > 0 and estimated_tokens > max_batch_tokens)):
            batches.append(current)
            current = [item]
            current_max_prompt = prompt_len
        else:
            current.append(item)
            current_max_prompt = candidate_max_prompt
    if current:
        batches.append(current)
    return batches


def normalize_messages(messages, media_root: Path | None = None, video_max_frames: int = 32,
                       video_max_side: int = 768, archiver: DailyArchiver | None = None,
                       request_id: str | None = None):
    normalized = []
    video_metadata = []
    saved_media = []
    for message in messages:
        role = message.get('role')
        if role not in ('system', 'user', 'assistant'):
            raise ValueError(f'Unsupported message role: {role}')
        content = message.get('content', '')
        if isinstance(content, str):
            normalized.append({'role': role, 'content': content})
            continue
        if not isinstance(content, list):
            raise ValueError('Message content must be a string or a list of text/image/video parts')
        parts = []
        for part in content:
            part_type = part.get('type')
            if part_type == 'text':
                parts.append({'type': 'text', 'text': part.get('text', '')})
            elif part_type == 'image_url':
                image_reference = part.get('image_url')
                if not isinstance(image_reference, dict):
                    raise ValueError('image_url must be an object containing url')
                image_url = image_reference.get('url', '')
                match = re.fullmatch(r'data:image/([a-zA-Z0-9.+-]+);base64,([A-Za-z0-9+/=]+)', image_url)
                if not match:
                    raise ValueError('Images must use a base64 data URL')
                img_ext = match.group(1).lower().replace('jpeg', 'jpg')
                b64_body = match.group(2)
                if len(b64_body) > 24_000_000:
                    raise ValueError('Encoded image exceeds the 18 MB limit')
                try:
                    image_bytes = base64.b64decode(b64_body, validate=True)
                except ValueError as exc:
                    raise ValueError('Invalid base64 image data') from exc
                image = load_image(BytesIO(image_bytes))
                if archiver is not None and archiver.enabled:
                    saved = archiver.save_media_bytes(
                        image_bytes, f'chat_image.{img_ext}', f'.{img_ext}', request_id or uuid.uuid4().hex[:8],
                    )
                    if saved:
                        saved_media.append(saved)
                parts.append({'type': 'image', 'image': image})
            elif part_type == 'video_url':
                video_reference = part.get('video_url')
                if not isinstance(video_reference, dict):
                    raise ValueError('video_url must be an object containing url')
                video_url = str(video_reference.get('url', '')).strip()
                if not video_url:
                    raise ValueError('video_url.url must not be empty')
                from serve.video_input import load_video

                match = re.fullmatch(r'data:video/([a-zA-Z0-9.+-]+);base64,([A-Za-z0-9+/=]+)', video_url)
                if match:
                    vid_ext = match.group(1).lower()
                    b64_body = match.group(2)
                    if len(b64_body) > 350_000_000:
                        raise ValueError('Encoded video exceeds the 256 MB limit')
                    try:
                        video_bytes = base64.b64decode(b64_body, validate=True)
                    except ValueError as exc:
                        raise ValueError('Invalid base64 video data') from exc
                    if archiver is not None and archiver.enabled:
                        saved = archiver.save_media_bytes(
                            video_bytes, f'chat_video.{vid_ext}', f'.{vid_ext}', request_id or uuid.uuid4().hex[:8],
                        )
                        if saved:
                            saved_media.append(saved)
                            frames, meta = load_video(Path(saved), max_frames=video_max_frames, max_side=video_max_side)
                        else:
                            with tempfile.TemporaryDirectory(prefix='.api-b64-video-') as tmpdir:
                                tmp_file = Path(tmpdir) / f'upload.{vid_ext}'
                                tmp_file.write_bytes(video_bytes)
                                frames, meta = load_video(tmp_file, max_frames=video_max_frames, max_side=video_max_side)
                    else:
                        with tempfile.TemporaryDirectory(prefix='.api-b64-video-') as tmpdir:
                            tmp_file = Path(tmpdir) / f'upload.{vid_ext}'
                            tmp_file.write_bytes(video_bytes)
                            frames, meta = load_video(tmp_file, max_frames=video_max_frames, max_side=video_max_side)
                else:
                    if video_url.startswith(('http://', 'https://')):
                        raise ValueError('Remote video URLs are not supported; use a base64 data URL or server path')
                    if media_root is None:
                        raise ValueError('media_root is not configured for local video paths')
                    resolved = resolve_media_path(video_url, media_root)
                    if resolved.suffix.lower() not in VIDEO_EXTENSIONS:
                        raise ValueError('Unsupported video container format')
                    saved_media.append(str(resolved))
                    frames, meta = load_video(resolved, max_frames=video_max_frames, max_side=video_max_side)
                parts.append({'type': 'video', 'video': frames})
                video_metadata.append(meta)
            else:
                raise ValueError('Only text, image_url, and video_url content parts are supported')
        normalized.append({'role': role, 'content': parts})
    if not normalized or not any(message['role'] == 'user' for message in normalized):
        raise ValueError('At least one user message is required')
    video_kwargs = {}
    if video_metadata:
        video_kwargs = {
            'do_sample_frames': False,
            'video_metadata': video_metadata,
            'size': {'shortest_edge': 4096, 'longest_edge': 3_145_728},
        }
    return normalized, video_kwargs, saved_media


def is_oom_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return 'out of memory' in message or 'oom' in message or 'alloc failed' in message


class ServiceState:
    def __init__(self, args):
        self.args = args
        self.backend = None
        self.processor = None
        self.decode_graphs = None
        self.gdn_kernels = None
        self.torch = None
        self.start_time = time.time()
        self.metrics_lock = threading.Lock()
        self.requests = Counter()
        self.request_seconds = Counter()
        self.tokens_generated_total = 0
        self.batch_count = 0
        self.batch_items = 0
        self.batch_size_counts = Counter()
        self.oom_retries = 0
        self.ttft_histogram = LatencyHistogram()
        self.e2e_histogram = LatencyHistogram()
        self.inflight = 0
        self.prep_inflight = 0
        self.ready = False
        self.error = None
        self.batch_queue = None
        self.prep_executor = ThreadPoolExecutor(
            max_workers=max(4, min(32, int(getattr(args, 'prep_workers', 16)))),
            thread_name_prefix='api-prep',
        )
        archive_enabled = bool(getattr(args, 'archive', True))
        archive_dir = getattr(args, 'archive_dir', None) if archive_enabled else None
        self.archiver = DailyArchiver(archive_dir)
        self.npu_telemetry = {}
        self._telemetry_stop = threading.Event()
        self._telemetry_thread = None

    def _start_telemetry_poller(self):
        if self._telemetry_thread is not None:
            return
        self._telemetry_stop.clear()

        def poll_loop():
            while not self._telemetry_stop.is_set():
                snap = {}
                try:
                    res = subprocess.run(['npu-smi', 'info'], capture_output=True, text=True, timeout=3, check=False)
                    if res.returncode == 0:
                        parsed = parse_npu_smi_output(res.stdout)
                        if parsed:
                            snap['devices'] = parsed
                except Exception:
                    pass
                if self.torch is not None and hasattr(self.torch, 'npu'):
                    try:
                        dev_idx = int(str(self.args.device).split(':')[-1]) if ':' in str(self.args.device) else 0
                        snap['torch_allocated_bytes'] = int(self.torch.npu.memory_allocated(dev_idx))
                        snap['torch_reserved_bytes'] = int(self.torch.npu.memory_reserved(dev_idx))
                    except Exception:
                        pass
                if snap:
                    with self.metrics_lock:
                        self.npu_telemetry = snap
                self._telemetry_stop.wait(5.0)

        self._telemetry_thread = threading.Thread(target=poll_loop, daemon=True, name='npu-telemetry')
        self._telemetry_thread.start()

    def stop_background(self):
        self._telemetry_stop.set()
        if self._telemetry_thread is not None:
            self._telemetry_thread.join(timeout=2)
            self._telemetry_thread = None
        self.prep_executor.shutdown(wait=False)

    def initialize(self):
        import torch
        import torch_npu  # noqa: F401 - registers torch.npu backend
        from transformers import AutoConfig, AutoProcessor, Qwen3_5ForConditionalGeneration

        from qwen35_config import validate_model_config
        from ascend_inference import load_npu_packed_model, install_ascend_vision_optimizations

        torch.npu.set_device(self.args.device)
        dev_idx = int(str(self.args.device).split(':')[-1]) if ':' in str(self.args.device) else 0
        memory_limit_gb = getattr(self.args, 'memory_limit_gb', None)
        if memory_limit_gb is not None and memory_limit_gb > 0 and hasattr(torch.npu, 'set_per_process_memory_fraction'):
            total_gib = torch.npu.get_device_properties(dev_idx).total_memory / (1024 ** 3)
            fraction = min(1.0, float(memory_limit_gb) / max(total_gib, 1e-6))
            torch.npu.set_per_process_memory_fraction(fraction, dev_idx)
            api_logger.info(
                'Applied NPU memory cap: %.2f GiB (fraction=%.4f of %.2f GiB visible)',
                memory_limit_gb, fraction, total_gib,
            )

        config = AutoConfig.from_pretrained(self.args.model)
        validate_model_config(config.to_dict())
        quantization = getattr(config, 'quantization_config', None)
        if not isinstance(quantization, dict) or quantization.get('quant_method') != 'compressed-tensors':
            raise ValueError('The native Ascend backend requires compressed-tensors model weights')
        self.backend = load_npu_packed_model(
            Qwen3_5ForConditionalGeneration,
            self.args.model,
            config,
            device=self.args.device,
            attention=self.args.attention,
            adapter=Path(self.args.adapter) if self.args.adapter else None,
        )
        vision_chunk = int(getattr(self.args, 'vision_chunk_tokens', 8192) or 0)
        install_ascend_vision_optimizations(self.backend, max_visual_tokens=vision_chunk)
        if self.args.ascend_decode_graph:
            from ascend_inference import AscendDecodeGraphs

            buckets = parse_batch_buckets(getattr(self.args, 'batch_buckets', None))
            max_cached = int(getattr(self.args, 'max_cached_graphs', 4))
            max_cache_gb = float(getattr(self.args, 'max_graph_cache_gb', 5.5) or 0)
            max_cache_bytes = int(max_cache_gb * (1024 ** 3)) if max_cache_gb > 0 else None
            self.decode_graphs = AscendDecodeGraphs(
                self.backend,
                max_cached_graphs=max_cached,
                tier1_gen_budget=max(512, int(self.args.max_new_tokens)),
                batch_buckets=buckets,
                max_cache_bytes=max_cache_bytes,
            )
            api_logger.info(
                'AscendDecodeGraphs enabled: buckets=%s, max_cached=%d, cache_cap=%.1f GiB',
                buckets, max_cached, max_cache_gb,
            )
        else:
            self.decode_graphs = None
        if self.args.ascend_gdn:
            from ascend_inference import npu_gdn_kernels

            self.gdn_kernels = lambda: npu_gdn_kernels(fast_recurrent=True)
        else:
            from contextlib import nullcontext

            self.gdn_kernels = nullcontext
        self.backend.eval()
        self.backend.config.use_cache = True
        self.backend.config.text_config.use_cache = True
        self.processor = AutoProcessor.from_pretrained(self.args.model)
        self.processor.tokenizer.padding_side = 'left'
        if self.processor.tokenizer.pad_token_id is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token
        self.processor.image_processor.size['shortest_edge'] = self.args.min_pixels
        self.processor.image_processor.size['longest_edge'] = self.args.max_pixels
        for key, value in [('min_pixels', self.args.min_pixels), ('max_pixels', self.args.max_pixels)]:
            if hasattr(self.processor.image_processor, key):
                setattr(self.processor.image_processor, key, value)
        self.torch = torch

        if getattr(self.args, 'warmup', False) and self.decode_graphs is not None:
            self._warmup_engine()

        self._start_telemetry_poller()
        self.ready = True

    def _warmup_engine(self):
        t0 = time.perf_counter()
        try:
            eos = self._get_eos_ids()
            msg = [{'role': 'user', 'content': [{'type': 'text', 'text': 'hi'}]}]
            encoded = self.processor.apply_chat_template(
                msg, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors='pt', enable_thinking=False,
            ).to(self.args.device)
            with self.torch.inference_mode(), self.gdn_kernels():
                self.decode_graphs(encoded, 4, eos, self.processor.tokenizer.pad_token_id)
            api_logger.info('Engine warmup (bs=1 decode graph) finished in %.2fs', time.perf_counter() - t0)
        except Exception as exc:
            api_logger.warning('Engine warmup skipped due to error: %s', exc)

    def _get_eos_ids(self) -> set[int]:
        eos = self.backend.generation_config.eos_token_id
        eos_list = list(eos) if isinstance(eos, (list, tuple)) else ([eos] if eos is not None else [])
        if self.processor.tokenizer.eos_token_id is not None:
            eos_list.append(self.processor.tokenizer.eos_token_id)
        return set(eos_list)

    def prepare_media_payload(self, payload: MediaRequest, image_bytes: bytes | None = None,
                              uploaded_video_path: Path | None = None):
        video_kwargs = {}
        if image_bytes is not None:
            media = {'type': 'image', 'image': load_image(BytesIO(image_bytes))}
        elif uploaded_video_path is not None:
            from serve.video_input import load_video

            frames, metadata = load_video(
                uploaded_video_path,
                max_frames=int(getattr(self.args, 'video_max_frames', 32)),
                max_side=int(getattr(self.args, 'video_max_side', 768)),
            )
            media = {'type': 'video', 'video': frames}
            video_kwargs = {
                'do_sample_frames': False,
                'video_metadata': [metadata],
                'size': {'shortest_edge': 4096, 'longest_edge': 3_145_728},
            }
        else:
            if (payload.image_path is None) == (payload.video_path is None):
                raise ValueError('Provide exactly one of image_path or video_path')
            path = resolve_media_path(payload.image_path or payload.video_path, self.args.media_root)
            if payload.video_path is not None:
                if path.suffix.lower() not in VIDEO_EXTENSIONS:
                    raise ValueError('Unsupported video format; expected MP4/MOV/MKV/AVI/WEBM')
                from serve.video_input import load_video

                frames, metadata = load_video(
                    path,
                    max_frames=int(getattr(self.args, 'video_max_frames', 32)),
                    max_side=int(getattr(self.args, 'video_max_side', 768)),
                )
                media = {'type': 'video', 'video': frames}
                video_kwargs = {
                    'do_sample_frames': False,
                    'video_metadata': [metadata],
                    'size': {'shortest_edge': 4096, 'longest_edge': 3_145_728},
                }
            else:
                media = {'type': 'image', 'image': load_image(path)}
        messages = [{'role': 'user', 'content': [media, {'type': 'text', 'text': payload.prompt}]}]
        gen_payload = {'max_tokens': payload.max_tokens} if payload.max_tokens else {}
        return messages, video_kwargs, gen_payload

    def encode_request_sync(self, kind, payload, image_bytes=None, uploaded_video_path=None, request_id=None):
        """Run media decoding + processor tokenization off the NPU thread so CPU overlaps with NPU."""
        saved_media = []
        if kind == 'media':
            messages, video_kwargs, gen_payload = self.prepare_media_payload(
                payload, image_bytes=image_bytes, uploaded_video_path=uploaded_video_path,
            )
        else:
            messages, video_kwargs, saved_media = normalize_messages(
                payload['messages'],
                media_root=self.args.media_root,
                video_max_frames=int(getattr(self.args, 'video_max_frames', 32)),
                video_max_side=int(getattr(self.args, 'video_max_side', 768)),
                archiver=self.archiver,
                request_id=request_id,
            )
            gen_payload = payload
        encoded = None
        prompt_tokens = 0
        if self.processor is not None:
            processor_kwargs = {'videos_kwargs': video_kwargs} if video_kwargs else {}
            encoded = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors='pt',
                enable_thinking=False,
                processor_kwargs=processor_kwargs,
            )
            prompt_tokens = int(encoded['input_ids'].shape[1])
        return {
            'messages': messages,
            'video_kwargs': video_kwargs,
            'payload': gen_payload,
            'encoded': encoded,
            'prompt_tokens': prompt_tokens,
            'has_video': bool(video_kwargs),
            'saved_media': saved_media,
        }

    async def enqueue(self, kind, payload, received_at=None, concurrent_at_arrival=1,
                      image_bytes=None, uploaded_video_path=None, stream_queue=None, request_id=None):
        loop = asyncio.get_running_loop()
        with self.metrics_lock:
            self.prep_inflight += 1
        try:
            prepared = await loop.run_in_executor(
                self.prep_executor, self.encode_request_sync, kind, payload,
                image_bytes, uploaded_video_path, request_id,
            )
        finally:
            with self.metrics_lock:
                self.prep_inflight -= 1
        future = loop.create_future()
        item = {
            'kind': kind,
            **prepared,
            'future': future,
            'loop': loop,
            'stream_queue': stream_queue,
            'received_at': received_at or time.perf_counter(),
            'concurrent_at_arrival': concurrent_at_arrival,
        }
        try:
            self.batch_queue.put_nowait(item)
        except asyncio.QueueFull as exc:
            raise HTTPException(
                status_code=429,
                detail='Inference queue is full; please retry shortly',
                headers={'Retry-After': '2'},
            ) from exc
        if stream_queue is not None:
            return future, prepared.get('saved_media', [])
        timeout = float(getattr(self.args, 'request_timeout', 300.0) or 300.0)
        try:
            result = await asyncio.wait_for(future, timeout=timeout)
            if prepared.get('saved_media'):
                result = {**result, 'saved_media': prepared['saved_media']}
            return result
        except asyncio.TimeoutError as exc:
            raise HTTPException(status_code=504, detail='Inference request timed out') from exc

    async def batch_worker(self):
        while True:
            first = await self.batch_queue.get()
            requests = [first]
            # Greedily drain already-queued requests first.
            while len(requests) < self.args.max_batch_size and not self.batch_queue.empty():
                try:
                    requests.append(self.batch_queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
            # Prep-aware coalescing: if sibling requests from the same burst are still decoding on CPU,
            # wait briefly so the burst executes as one full NPU batch instead of splitting 1 + (N-1).
            has_prep_siblings = self.prep_inflight > 0
            if len(requests) < self.args.max_batch_size and (self.args.batch_wait_ms > 0 or has_prep_siblings):
                now = asyncio.get_running_loop().time()
                base_wait_s = self.args.batch_wait_ms / 1000.0
                prep_wait_s = (
                    float(getattr(self.args, 'prep_video_wait_ms', 500)) / 1000.0
                    if first.get('has_video')
                    else float(getattr(self.args, 'prep_image_wait_ms', 150)) / 1000.0
                )
                base_deadline = now + base_wait_s
                prep_deadline = now + max(base_wait_s, prep_wait_s)
                while len(requests) < self.args.max_batch_size:
                    now = asyncio.get_running_loop().time()
                    if self.prep_inflight > 0:
                        remaining = prep_deadline - now
                    else:
                        remaining = base_deadline - now
                    if remaining <= 0:
                        break
                    try:
                        wait_slice = min(remaining, 0.02) if self.prep_inflight > 0 else remaining
                        requests.append(await asyncio.wait_for(self.batch_queue.get(), timeout=wait_slice))
                        # Once a new item arrives, drain anything else immediately ready.
                        while len(requests) < self.args.max_batch_size and not self.batch_queue.empty():
                            try:
                                requests.append(self.batch_queue.get_nowait())
                            except asyncio.QueueEmpty:
                                break
                    except asyncio.TimeoutError:
                        if self.prep_inflight == 0 and asyncio.get_running_loop().time() >= base_deadline:
                            break

            groups = {}
            for item in requests:
                has_video = bool(item.get('has_video'))
                is_stream = item.get('stream_queue') is not None
                key = (generation_key(item['payload'], self.args.max_new_tokens), has_video, is_stream)
                groups.setdefault(key, []).append(item)

            max_batch_tokens = int(getattr(self.args, 'max_batch_tokens', 24576) or 0)
            for (_, has_video, _), group in groups.items():
                size_limit = self.args.max_video_batch_size if has_video else self.args.max_image_batch_size
                sub_batches = split_group_by_budget(group, size_limit, max_batch_tokens, self.args.max_new_tokens)
                try:
                    for batch in sub_batches:
                        outputs = await asyncio.to_thread(self._execute_batch_with_oom_retry, batch)
                        for item, output in zip(batch, outputs):
                            if not item['future'].done():
                                item['future'].set_result(output)
                except Exception as exc:
                    for item in group:
                        if not item['future'].done():
                            item['future'].set_exception(exc)
                        sq = item.get('stream_queue')
                        if sq is not None:
                            sq.put_nowait({'error': str(exc)})
                finally:
                    for _ in group:
                        self.batch_queue.task_done()

    def _execute_batch_with_oom_retry(self, batch):
        try:
            return self.generate_batch(batch)
        except RuntimeError as exc:
            if not is_oom_error(exc):
                raise
            with self.metrics_lock:
                self.oom_retries += 1
            api_logger.warning('NPU OOM encountered for batch_size=%d; clearing cache and splitting', len(batch))
            if self.decode_graphs is not None:
                self.decode_graphs.clear()
            if self.torch is not None and hasattr(self.torch, 'npu'):
                self.torch.npu.empty_cache()
            has_streamed = any(item.get('_stream_started') for item in batch)
            if len(batch) <= 1 or has_streamed:
                raise RuntimeError('NPU out of memory during inference') from exc
            mid = len(batch) // 2
            left = self._execute_batch_with_oom_retry(batch[:mid])
            right = self._execute_batch_with_oom_retry(batch[mid:])
            return left + right

    def generate_batch(self, requests):
        generation_started = time.perf_counter()
        first_token_times = []

        def record_first_token(timestamp):
            if not first_token_times:
                first_token_times.append(timestamp)

        generation_keys = {generation_key(request['payload'], self.args.max_new_tokens) for request in requests}
        if len(generation_keys) != 1:
            raise ValueError('A generation batch must use matching decoding parameters')
        max_new_tokens, temperature, top_p = next(iter(generation_keys))
        is_stream = any(req.get('stream_queue') is not None for req in requests)

        with self.metrics_lock:
            self.batch_count += 1
            self.batch_items += len(requests)
            self.batch_size_counts[len(requests)] += 1

        encoded = []
        for request in requests:
            if request.get('encoded') is not None:
                encoded.append(request['encoded'])
            else:
                processor_kwargs = {'videos_kwargs': request['video_kwargs']} if request['video_kwargs'] else {}
                encoded.append(self.processor.apply_chat_template(
                    request['messages'],
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors='pt',
                    enable_thinking=False,
                    processor_kwargs=processor_kwargs,
                ))

        pad_id = self.processor.tokenizer.pad_token_id
        inputs = merge_inputs(encoded, pad_id).to(self.args.device)
        eos_set = self._get_eos_ids()
        stop_ids = eos_set | {pad_id}
        prompt_lengths = [int(inputs['attention_mask'][i].sum().item()) for i in range(len(requests))]

        use_graph = (
            self.decode_graphs is not None
            and temperature == 0.0
        )

        # Track per-row incremental tokens for early non-streaming release and SSE streaming.
        row_tokens = [[] for _ in requests]
        row_emitted_text = ['' for _ in requests]
        row_finished = [False for _ in requests]
        row_completed_at = [None for _ in requests]
        row_answers = [None for _ in requests]

        def build_row_answer(index, token_list, finished_at):
            finish_pos = next((pos for pos, tok in enumerate(token_list) if tok in stop_ids), None)
            completion = token_list if finish_pos is None else token_list[:finish_pos + 1]
            completion_tokens = len(completion)
            finish_reason = 'length' if (finish_pos is None and completion_tokens >= max_new_tokens) else 'stop'
            first_at = first_token_times[0] if first_token_times else finished_at
            received_at = requests[index]['received_at']
            end_to_end = max(0.0, finished_at - received_at)
            ttft = max(0.0, first_at - received_at)
            decode_seconds = max(finished_at - first_at, 1e-6)
            return {
                'answer': self.processor.decode(completion, skip_special_tokens=True),
                'prompt_tokens': prompt_lengths[index],
                'completion_tokens': completion_tokens,
                'finish_reason': finish_reason,
                'first_token_seconds': ttft,
                'end_to_end_seconds': end_to_end,
                'average_tps': completion_tokens / decode_seconds,
                'concurrent_at_arrival': requests[index]['concurrent_at_arrival'],
                'batch_size': len(requests),
                'generation_seconds': max(0.0, finished_at - generation_started),
            }

        def on_step(step_token_rows, unfinished_flags, generated_count):
            now = time.perf_counter()
            for idx, (new_toks, alive) in enumerate(zip(step_token_rows, unfinished_flags)):
                if row_finished[idx]:
                    continue
                for tok in new_toks:
                    if tok in stop_ids:
                        row_tokens[idx].append(tok)
                        alive = False
                        break
                    row_tokens[idx].append(tok)
                sq = requests[idx].get('stream_queue')
                loop = requests[idx].get('loop')
                if sq is not None and loop is not None:
                    decoded_so_far = self.processor.decode(row_tokens[idx], skip_special_tokens=True)
                    # Hold back incomplete UTF-8 replacement character until next token completes it.
                    if decoded_so_far.endswith('\ufffd') and alive:
                        decoded_so_far = decoded_so_far[:-1]
                    delta = decoded_so_far[len(row_emitted_text[idx]):]
                    if delta:
                        row_emitted_text[idx] = decoded_so_far
                        requests[idx]['_stream_started'] = True
                        loop.call_soon_threadsafe(sq.put_nowait, {'delta': delta})
                if not alive or len(row_tokens[idx]) >= max_new_tokens:
                    row_finished[idx] = True
                    row_completed_at[idx] = now
                    ans = build_row_answer(idx, row_tokens[idx], now)
                    row_answers[idx] = ans
                    if sq is not None and loop is not None:
                        final_text = ans['answer']
                        tail = final_text[len(row_emitted_text[idx]):]
                        if tail:
                            row_emitted_text[idx] = final_text
                            loop.call_soon_threadsafe(sq.put_nowait, {'delta': tail})
                        loop.call_soon_threadsafe(
                            sq.put_nowait,
                            {'done': True, 'finish_reason': ans['finish_reason'], 'result': ans},
                        )
                    elif loop is not None:
                        # Early-release completed short requests without waiting for longer rows in the batch.
                        fut = requests[idx].get('future')
                        if fut is not None and not fut.done():
                            loop.call_soon_threadsafe(lambda f=fut, a=ans: (not f.done()) and f.set_result(a))

        with self.torch.inference_mode(), self.gdn_kernels():
            if use_graph:
                output = self.decode_graphs(
                    inputs,
                    max_new_tokens,
                    eos_set,
                    pad_id,
                    on_first_token=record_first_token,
                    on_step=on_step,
                    force_step_one=is_stream,
                )
            else:
                generation = {
                    'max_new_tokens': max_new_tokens,
                    'do_sample': temperature > 0.0,
                    'use_cache': True,
                    'pad_token_id': pad_id,
                    'eos_token_id': sorted(eos_set),
                }
                if temperature > 0.0:
                    generation['temperature'] = temperature
                    generation['top_p'] = top_p
                output = self.backend.generate(
                    **inputs,
                    streamer=FirstTokenRecorder(record_first_token),
                    **generation,
                )

        completed_at = time.perf_counter()
        if not first_token_times:
            first_token_times.append(completed_at)
        new_tokens = output[:, inputs['input_ids'].shape[1]:]

        answers = []
        for idx, token_row in enumerate(new_tokens.tolist()):
            if row_answers[idx] is not None:
                ans = row_answers[idx]
            else:
                ans = build_row_answer(idx, token_row, row_completed_at[idx] or completed_at)
                sq = requests[idx].get('stream_queue')
                loop = requests[idx].get('loop')
                if sq is not None and loop is not None and not row_finished[idx]:
                    tail = ans['answer'][len(row_emitted_text[idx]):]
                    if tail:
                        loop.call_soon_threadsafe(sq.put_nowait, {'delta': tail})
                    loop.call_soon_threadsafe(
                        sq.put_nowait,
                        {'done': True, 'finish_reason': ans['finish_reason'], 'result': ans},
                    )
            answers.append(ans)

        batch_output_tokens = sum(answer['completion_tokens'] for answer in answers)
        batch_seconds = max(completed_at - generation_started, 1e-6)
        batch_tps = batch_output_tokens / batch_seconds
        with self.metrics_lock:
            self.tokens_generated_total += batch_output_tokens
            for answer in answers:
                self.ttft_histogram.observe(answer['first_token_seconds'])
                self.e2e_histogram.observe(answer['end_to_end_seconds'])
        for answer in answers:
            answer['batch_output_tokens'] = batch_output_tokens
            answer['batch_seconds'] = batch_seconds
            answer['batch_tps'] = batch_tps
        batch_summary = {
            'event': 'batch_summary',
            'media_type': 'video' if any(r.get('has_video') for r in requests) else 'image_or_text',
            'batch_size': len(requests),
            'batch_output_tokens': batch_output_tokens,
            'batch_seconds': round(batch_seconds, 2),
            'batch_tps': round(batch_tps, 1),
            'batch_qps': round(len(requests) / batch_seconds, 2),
        }
        api_logger.info('%s', json.dumps(batch_summary, ensure_ascii=False))
        self.archiver.append_jsonl('batch_summary.jsonl', batch_summary)
        return answers


def create_app(args):
    state = ServiceState(args)

    @asynccontextmanager
    async def lifespan(app):
        try:
            await asyncio.to_thread(state.initialize)
            state.batch_queue = asyncio.Queue(maxsize=args.max_queue_size)
            app.state.batch_worker = asyncio.create_task(state.batch_worker())
        except Exception as exc:
            state.error = str(exc)
            raise
        try:
            yield
        finally:
            if hasattr(app.state, 'batch_worker'):
                app.state.batch_worker.cancel()
                try:
                    await app.state.batch_worker
                except asyncio.CancelledError:
                    pass
            state.stop_background()

    app = FastAPI(title='Qwen3.5 Ascend Inference API', lifespan=lifespan)

    @app.middleware('http')
    async def record_inference_metrics(request: APIRequest, call_next):
        if request.method != 'POST' or request.url.path not in (
                '/infer', '/infer/upload', '/v1/chat/completions'):
            return await call_next(request)
        started = time.perf_counter()
        request.state.inference_received_at = started
        request.state.request_id = uuid.uuid4().hex[:8]
        with state.metrics_lock:
            if state.inflight >= args.max_queue_size:
                state.requests['429'] += 1
                return JSONResponse(
                    {'detail': 'Server overloaded; retry shortly'},
                    status_code=429,
                    headers={'Retry-After': '2'},
                )
            state.inflight += 1
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            if status < 400:
                result = getattr(request.state, 'inference_result', None)
                if result is not None:
                    event = {
                        'endpoint': request.url.path,
                        'status': status,
                        **getattr(request.state, 'inference_context', {}),
                        'total_seconds': round(result['end_to_end_seconds'], 2),
                        'ttft_seconds': round(result['first_token_seconds'], 2),
                        'output_tokens': result['completion_tokens'],
                        'avg_tps': round(result['average_tps'], 1),
                        'concurrent': result['concurrent_at_arrival'],
                        'batch_size': result['batch_size'],
                    }
                    api_logger.info('%s', json.dumps(event, ensure_ascii=False))
                    archive_record = {
                        'request_id': getattr(request.state, 'request_id', None),
                        **event,
                        'answer': result.get('answer', ''),
                    }
                    saved_media = getattr(request.state, 'saved_media', None) or result.get('saved_media')
                    if saved_media:
                        archive_record['archived_media'] = saved_media
                    state.archiver.append_jsonl('qa_log.jsonl', archive_record)
            elif status >= 400:
                event = {
                    'endpoint': request.url.path,
                    'status': status,
                    **getattr(request.state, 'inference_context', {}),
                    'total_seconds': round(time.perf_counter() - started, 2),
                }
                api_logger.error('%s', json.dumps(event, ensure_ascii=False))
                state.archiver.append_jsonl('qa_log.jsonl', {
                    'request_id': getattr(request.state, 'request_id', None),
                    **event,
                })
            return response
        except Exception:
            api_logger.exception('%s %s -> unhandled error', request.method, request.url.path)
            raise
        finally:
            elapsed = time.perf_counter() - started
            with state.metrics_lock:
                state.inflight -= 1
                state.requests[str(status)] += 1
                state.request_seconds[str(status)] += elapsed

    @app.get('/health')
    async def health():
        healthy = state.ready
        queue_depth = state.batch_queue.qsize() if state.batch_queue is not None else 0
        return JSONResponse({
            'status': 'ok' if healthy else 'unavailable',
            'backend': args.backend,
            'memory_profile': getattr(args, 'memory_profile', '32g'),
            'queue_depth': queue_depth,
            'inflight': state.inflight,
            'uptime_seconds': round(time.time() - state.start_time, 1),
        }, status_code=200 if healthy else 503)

    @app.get('/metrics', response_class=PlainTextResponse)
    async def metrics():
        queue_depth = state.batch_queue.qsize() if state.batch_queue is not None else 0
        captures = getattr(state.decode_graphs, 'capture_count', 0) if state.decode_graphs else 0
        replays = getattr(state.decode_graphs, 'replay_count', 0) if state.decode_graphs else 0
        with state.metrics_lock:
            rows = ['# HELP inference_requests_total Requests by HTTP status.',
                    '# TYPE inference_requests_total counter']
            rows.extend(f'inference_requests_total{{status="{code}"}} {count}'
                        for code, count in sorted(state.requests.items()))
            rows.extend(['# HELP inference_request_duration_seconds_sum Total request duration.',
                         '# TYPE inference_request_duration_seconds_sum counter'])
            rows.extend(f'inference_request_duration_seconds_sum{{status="{code}"}} {duration:.6f}'
                        for code, duration in sorted(state.request_seconds.items()))
            rows.extend(['# HELP inference_requests_in_flight Current requests.',
                         '# TYPE inference_requests_in_flight gauge',
                         f'inference_requests_in_flight {state.inflight}',
                         '# HELP inference_queue_depth Queued requests waiting for batch execution.',
                         '# TYPE inference_queue_depth gauge',
                         f'inference_queue_depth {queue_depth}',
                         '# HELP inference_service_uptime_seconds Service uptime.',
                         '# TYPE inference_service_uptime_seconds gauge',
                         f'inference_service_uptime_seconds {time.time() - state.start_time:.3f}',
                         '# HELP inference_tokens_generated_total Total generated completion tokens.',
                         '# TYPE inference_tokens_generated_total counter',
                         f'inference_tokens_generated_total {state.tokens_generated_total}',
                         '# HELP inference_batches_total Model forward batches.',
                         '# TYPE inference_batches_total counter',
                         f'inference_batches_total {state.batch_count}',
                         '# HELP inference_batch_items_total Requests handled by model batches.',
                         '# TYPE inference_batch_items_total counter',
                         f'inference_batch_items_total {state.batch_items}',
                         '# HELP inference_decode_graph_captures_total Captured NPU decode graphs.',
                         '# TYPE inference_decode_graph_captures_total counter',
                         f'inference_decode_graph_captures_total {captures}',
                         '# HELP inference_decode_graph_replays_total Replayed NPU decode graph steps.',
                         '# TYPE inference_decode_graph_replays_total counter',
                         f'inference_decode_graph_replays_total {replays}',
                         '# HELP inference_oom_retries_total Batches recovered via OOM split-retry.',
                         '# TYPE inference_oom_retries_total counter',
                         f'inference_oom_retries_total {state.oom_retries}',
                         '# HELP inference_batch_size_total Number of batches by batch size.',
                         '# TYPE inference_batch_size_total counter'])
            rows.extend(f'inference_batch_size_total{{size="{size}"}} {count}'
                        for size, count in sorted(state.batch_size_counts.items()))
            rows.extend(state.ttft_histogram.render('inference_ttft_seconds', 'Time to first token in seconds.'))
            rows.extend(state.e2e_histogram.render('inference_e2e_seconds', 'End-to-end request latency in seconds.'))

            telemetry = dict(state.npu_telemetry)
        if 'torch_allocated_bytes' in telemetry:
            rows.extend([
                '# HELP npu_torch_allocated_bytes PyTorch allocated NPU HBM bytes.',
                '# TYPE npu_torch_allocated_bytes gauge',
                f'npu_torch_allocated_bytes {telemetry["torch_allocated_bytes"]}',
                '# HELP npu_torch_reserved_bytes PyTorch reserved NPU HBM bytes.',
                '# TYPE npu_torch_reserved_bytes gauge',
                f'npu_torch_reserved_bytes {telemetry["torch_reserved_bytes"]}',
            ])
        for dev in telemetry.get('devices', ()):
            lbl = f'npu="{dev["npu_id"]}",chip="{dev["chip_id"]}",name="{dev["name"]}"'
            if dev.get('hbm_used_mb') is not None:
                rows.append(f'npu_hbm_used_bytes{{{lbl}}} {dev["hbm_used_mb"] * 1024 * 1024}')
            if dev.get('hbm_total_mb') is not None:
                rows.append(f'npu_hbm_total_bytes{{{lbl}}} {dev["hbm_total_mb"] * 1024 * 1024}')
            if dev.get('aicore_pct') is not None:
                rows.append(f'npu_aicore_utilization_percent{{{lbl}}} {dev["aicore_pct"]}')
            if dev.get('temp_c') is not None:
                rows.append(f'npu_temperature_celsius{{{lbl}}} {dev["temp_c"]}')
            if dev.get('power_w') is not None:
                rows.append(f'npu_power_watts{{{lbl}}} {dev["power_w"]}')
        return '\n'.join(rows) + '\n'

    @app.get('/v1/models')
    async def models():
        return {'object': 'list', 'data': [{'id': args.served_model_name, 'object': 'model',
                                            'owned_by': 'project'}]}

    @app.post('/v1/chat/completions')
    async def chat_completions(payload: ChatRequest, request: APIRequest):
        data = payload.model_dump(exclude_none=True)
        if payload.max_tokens and payload.max_tokens > args.max_new_tokens:
            raise HTTPException(status_code=400, detail=f'max_tokens cannot exceed {args.max_new_tokens}')
        model_name = data.get('model') or args.served_model_name
        request_id = getattr(request.state, 'request_id', uuid.uuid4().hex[:8])
        prompt_text = extract_prompt_text(payload.messages)
        request.state.inference_context = {'prompt': prompt_text, 'stream': bool(payload.stream)}
        try:
            if payload.stream:
                stream_queue = asyncio.Queue()
                _, saved_media = await state.enqueue(
                    'chat', data,
                    received_at=request.state.inference_received_at,
                    concurrent_at_arrival=state.inflight,
                    stream_queue=stream_queue,
                    request_id=request_id,
                )
                completion_id = f'chatcmpl-{int(time.time() * 1000)}'
                created = int(time.time())

                async def sse_generator():
                    first_chunk = {
                        'id': completion_id,
                        'object': 'chat.completion.chunk',
                        'created': created,
                        'model': model_name,
                        'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}],
                    }
                    yield f'data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n'
                    timeout = float(getattr(args, 'request_timeout', 300.0) or 300.0)
                    while True:
                        try:
                            event = await asyncio.wait_for(stream_queue.get(), timeout=timeout)
                        except asyncio.TimeoutError:
                            err_chunk = {'error': {'message': 'Stream timed out'}}
                            yield f'data: {json.dumps(err_chunk, ensure_ascii=False)}\n\n'
                            break
                        if 'error' in event:
                            err_chunk = {'error': {'message': event['error']}}
                            yield f'data: {json.dumps(err_chunk, ensure_ascii=False)}\n\n'
                            break
                        if 'delta' in event:
                            chunk = {
                                'id': completion_id,
                                'object': 'chat.completion.chunk',
                                'created': created,
                                'model': model_name,
                                'choices': [{'index': 0, 'delta': {'content': event['delta']}, 'finish_reason': None}],
                            }
                            yield f'data: {json.dumps(chunk, ensure_ascii=False)}\n\n'
                        if event.get('done'):
                            res = event.get('result') or {}
                            if res:
                                log_event = {
                                    'endpoint': '/v1/chat/completions',
                                    'status': 200,
                                    'prompt': prompt_text,
                                    'stream': True,
                                    'total_seconds': round(res.get('end_to_end_seconds', 0.0), 2),
                                    'ttft_seconds': round(res.get('first_token_seconds', 0.0), 2),
                                    'output_tokens': res.get('completion_tokens', 0),
                                    'avg_tps': round(res.get('average_tps', 0.0), 1),
                                    'concurrent': res.get('concurrent_at_arrival', 1),
                                    'batch_size': res.get('batch_size', 1),
                                }
                                api_logger.info('%s', json.dumps(log_event, ensure_ascii=False))
                                rec = {'request_id': request_id, **log_event, 'answer': res.get('answer', '')}
                                if saved_media:
                                    rec['archived_media'] = saved_media
                                state.archiver.append_jsonl('qa_log.jsonl', rec)
                            final_chunk = {
                                'id': completion_id,
                                'object': 'chat.completion.chunk',
                                'created': created,
                                'model': model_name,
                                'choices': [{'index': 0, 'delta': {}, 'finish_reason': event.get('finish_reason', 'stop')}],
                            }
                            yield f'data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n'
                            yield 'data: [DONE]\n\n'
                            break

                return StreamingResponse(
                    sse_generator(),
                    media_type='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
                )

            result = await state.enqueue(
                'chat', data,
                received_at=request.state.inference_received_at,
                concurrent_at_arrival=state.inflight,
                request_id=request_id,
            )
            request.state.inference_result = result
            response = {
                'id': f'chatcmpl-{int(time.time() * 1000)}',
                'object': 'chat.completion',
                'created': int(time.time()),
                'model': model_name,
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': result['answer']},
                             'finish_reason': result['finish_reason']}],
                'usage': {
                    'prompt_tokens': result['prompt_tokens'],
                    'completion_tokens': result['completion_tokens'],
                    'total_tokens': result['prompt_tokens'] + result['completion_tokens'],
                },
            }
            return JSONResponse(response)
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post('/infer', response_class=PlainTextResponse)
    async def infer(payload: MediaRequest, request: APIRequest):
        if payload.max_tokens and payload.max_tokens > args.max_new_tokens:
            raise HTTPException(status_code=400, detail=f'max_tokens cannot exceed {args.max_new_tokens}')
        try:
            request.state.inference_context = {
                'media_path': payload.image_path or payload.video_path,
                'prompt': payload.prompt,
            }
            result = await state.enqueue(
                'media', payload,
                received_at=request.state.inference_received_at,
                concurrent_at_arrival=state.inflight,
            )
            request.state.inference_result = result
            return result['answer']
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post('/infer/upload', response_class=PlainTextResponse)
    async def infer_upload(request: APIRequest, prompt: str = Form(min_length=1),
                           file: UploadFile = File(...), max_tokens: int | None = Form(default=None)):
        if max_tokens is not None and (max_tokens < 1 or max_tokens > args.max_new_tokens):
            raise HTTPException(status_code=400, detail=f'max_tokens must be between 1 and {args.max_new_tokens}')
        filename = Path(file.filename or '').name
        request.state.inference_context = {'filename': filename, 'prompt': prompt}
        suffix = Path(filename).suffix.lower()
        is_image = suffix in IMAGE_EXTENSIONS
        is_video = suffix in VIDEO_EXTENSIONS
        if not (is_image or is_video):
            raise HTTPException(status_code=400, detail='Upload a JPG, PNG, WEBP, or MP4/MOV/MKV/AVI/WEBM file')
        limit = 256 * 1024 * 1024 if is_video else 18 * 1024 * 1024
        request_id = getattr(request.state, 'request_id', uuid.uuid4().hex[:8])
        try:
            if is_image:
                chunks = []
                total_bytes = 0
                while chunk := await file.read(1024 * 1024):
                    total_bytes += len(chunk)
                    if total_bytes > limit:
                        raise HTTPException(status_code=413, detail='Uploaded file exceeds the size limit')
                    chunks.append(chunk)
                raw_bytes = b''.join(chunks)
                if state.archiver.enabled:
                    saved_path = await asyncio.to_thread(
                        state.archiver.save_media_bytes, raw_bytes, filename, suffix, request_id,
                    )
                    if saved_path:
                        request.state.saved_media = saved_path
                media_request = MediaRequest(prompt=prompt, image_path='memory-upload', max_tokens=max_tokens)
                result = await state.enqueue(
                    'media', media_request,
                    received_at=request.state.inference_received_at,
                    concurrent_at_arrival=state.inflight,
                    image_bytes=raw_bytes,
                    request_id=request_id,
                )
                request.state.inference_result = result
                return result['answer']

            if state.archiver.enabled:
                # Stream video directly into the daily archive folder (zero extra copy).
                archived_video = state.archiver.allocate_media_path(filename, suffix, request_id)
                total_bytes = 0
                try:
                    with archived_video.open('wb') as destination:
                        while chunk := await file.read(1024 * 1024):
                            total_bytes += len(chunk)
                            if total_bytes > limit:
                                raise HTTPException(status_code=413, detail='Uploaded file exceeds the size limit')
                            destination.write(chunk)
                except BaseException:
                    archived_video.unlink(missing_ok=True)
                    raise
                request.state.saved_media = str(archived_video)
                media_request = MediaRequest(prompt=prompt, video_path=str(archived_video), max_tokens=max_tokens)
                result = await state.enqueue(
                    'media', media_request,
                    received_at=request.state.inference_received_at,
                    concurrent_at_arrival=state.inflight,
                    uploaded_video_path=archived_video,
                    request_id=request_id,
                )
                request.state.inference_result = result
                return result['answer']

            media_root = args.media_root.resolve()
            with tempfile.TemporaryDirectory(prefix='.api-upload-', dir=media_root) as directory:
                temporary_path = Path(directory) / f'upload{suffix}'
                total_bytes = 0
                with temporary_path.open('wb') as destination:
                    while chunk := await file.read(1024 * 1024):
                        total_bytes += len(chunk)
                        if total_bytes > limit:
                            raise HTTPException(status_code=413, detail='Uploaded file exceeds the size limit')
                        destination.write(chunk)
                media_request = MediaRequest(
                    prompt=prompt,
                    video_path=str(temporary_path),
                    max_tokens=max_tokens,
                )
                result = await state.enqueue(
                    'media', media_request,
                    received_at=request.state.inference_received_at,
                    concurrent_at_arrival=state.inflight,
                    uploaded_video_path=temporary_path,
                    request_id=request_id,
                )
                request.state.inference_result = result
                return result['answer']
        except HTTPException:
            raise
        except OSError as exc:
            raise HTTPException(status_code=500, detail='Unable to store uploaded file') from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        finally:
            await file.close()

    return app


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('ascend',), default=os.getenv('INFERENCE_BACKEND', 'ascend'))
    parser.add_argument('--model', default=os.getenv('MODEL_PATH', '/data/quant/model/base'))
    parser.add_argument('--adapter', default=os.getenv('LORA_PATH', '/data/quant/model/adapter'))
    parser.add_argument('--device', default=os.getenv('ASCEND_EVAL_DEVICE', 'npu:0'))
    parser.add_argument('--attention', default=os.getenv('ASCEND_ATTENTION', 'sdpa'))
    parser.add_argument('--memory-profile', choices=('32g', '64g'),
                        default=os.getenv('ASCEND_MEMORY_PROFILE', '32g'))
    parser.add_argument('--memory-limit-gb', type=float,
                        default=float(os.getenv('ASCEND_MEMORY_LIMIT_GB')) if os.getenv('ASCEND_MEMORY_LIMIT_GB') else None,
                        help='Hard PyTorch NPU HBM cap in GiB via set_per_process_memory_fraction (e.g. 28.8 for 32GB simulation)')
    parser.add_argument('--ascend-gdn', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--ascend-decode-graph', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--warmup', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--min-pixels', type=int, default=16384)
    parser.add_argument('--max-pixels', type=int, default=458752)
    parser.add_argument('--video-max-frames', type=int, default=32)
    parser.add_argument('--video-max-side', type=int, default=768)
    parser.add_argument('--max-new-tokens', type=int, default=512)
    parser.add_argument('--max-batch-size', type=int, default=None)
    parser.add_argument('--max-image-batch-size', type=int, default=None)
    parser.add_argument('--max-video-batch-size', type=int, default=None)
    parser.add_argument('--batch-buckets', default=None)
    parser.add_argument('--max-cached-graphs', type=int, default=None)
    parser.add_argument('--max-graph-cache-gb', type=float, default=None)
    parser.add_argument('--vision-chunk-tokens', type=int, default=None)
    parser.add_argument('--max-batch-tokens', type=int, default=None)
    parser.add_argument('--batch-wait-ms', type=int, default=15)
    parser.add_argument('--prep-image-wait-ms', type=int, default=150)
    parser.add_argument('--prep-video-wait-ms', type=int, default=500)
    parser.add_argument('--max-queue-size', type=int, default=128)
    parser.add_argument('--prep-workers', type=int, default=16)
    parser.add_argument('--request-timeout', type=float, default=300.0)
    parser.add_argument('--media-root', type=Path, default=os.getenv('INFERENCE_MEDIA_ROOT', '/data/quant/data'),
                        help='Directory containing files available to POST /infer')
    parser.add_argument('--archive', action=argparse.BooleanOptionalAction, default=True,
                        help='Archive daily QA logs, batch summaries, and uploaded media')
    parser.add_argument('--archive-dir', type=Path,
                        default=Path(os.getenv('INFERENCE_ARCHIVE_DIR', '/data/quant/serve_data')),
                        help='Root directory for daily archived QA logs and uploaded media')
    parser.add_argument('--served-model-name', default=os.getenv('SERVED_MODEL_NAME', 'qwen3.5-9b-quant'))
    parser.add_argument('--host', default=os.getenv('API_HOST', '0.0.0.0'))
    parser.add_argument('--port', type=int, default=int(os.getenv('API_PORT', '8000')))
    args = parser.parse_args(argv)

    profile = MEMORY_PROFILES[args.memory_profile]
    for field, default_value in profile.items():
        if getattr(args, field) is None:
            setattr(args, field, default_value)

    if (args.max_new_tokens < 1 or args.max_pixels < args.min_pixels or args.max_batch_size < 1
            or args.max_image_batch_size < 1 or args.max_video_batch_size < 1
            or args.batch_wait_ms < 0 or args.max_queue_size < 1 or args.request_timeout <= 0):
        parser.error('Token, pixel, timeout, or batching limits are invalid')
    return args


if __name__ == '__main__':
    import uvicorn

    options = parse_args()
    uvicorn.run(create_app(options), host=options.host, port=options.port, access_log=False)

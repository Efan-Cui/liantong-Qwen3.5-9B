"""Shared Ascend generation path for Python callers and FastAPI."""
import logging
from pathlib import Path
import threading
import time

from ..config import InferenceConfig, parse_batch_buckets
from .media import media_messages
from .scheduler import generation_key, merge_inputs

api_logger = logging.getLogger('inference_api')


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


class BatchEngine:
    def __init__(self, args):
        self.args = args
        self.backend = None
        self.processor = None
        self.decode_graphs = None
        self.gdn_kernels = None
        self.torch = None

    def initialize(self):
        import torch
        import torch_npu  # noqa: F401 - registers torch.npu backend
        from transformers import AutoConfig, AutoProcessor, Qwen3_5ForConditionalGeneration

        from ..model_config import validate_model_config
        from .loader import load_npu_packed_model
        from ..optimization.vision import install_ascend_vision_optimizations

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
            from ..optimization.decode_graph import AscendDecodeGraphs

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
            from ..optimization.kernels import npu_gdn_kernels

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

    def encode(self, messages, video_kwargs):
        return self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors='pt', enable_thinking=False,
            processor_kwargs={'videos_kwargs': video_kwargs} if video_kwargs else {},
        )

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

        encoded = []
        for request in requests:
            feature = request.get('encoded')
            if feature is None:
                feature = self.encode(request['messages'], request['video_kwargs'])
            encoded.append(feature)

        pad_id = self.processor.tokenizer.pad_token_id
        inputs = merge_inputs(encoded, pad_id).to(self.args.device)
        eos_set = self._get_eos_ids()
        stop_ids = eos_set | {pad_id}
        prompt_lengths = [int(inputs['attention_mask'][i].sum().item()) for i in range(len(requests))]

        use_graph = self.decode_graphs is not None and temperature == 0.0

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

        for answer in answers:
            answer['batch_seconds'] = max(completed_at - generation_started, 1e-6)
        return answers


class InferenceEngine(BatchEngine):
    """Load once and reuse for local image, video or text questions."""

    def __init__(self, model_path, adapter_path=None, device='npu:0', memory_profile='32g',
                 *, max_new_tokens=512, memory_limit_gb=None):
        super().__init__(InferenceConfig(
            model=model_path, adapter=adapter_path, device=device, memory_profile=memory_profile,
            max_new_tokens=max_new_tokens, memory_limit_gb=memory_limit_gb,
        ))
        self._lock = threading.Lock()
        self.initialize()

    def infer(self, prompt, *, image_path=None, video_path=None, max_tokens=None):
        """Return only the generated text. Calls on one engine share its graph cache."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('prompt must contain text')
        limit = self.args.max_new_tokens if max_tokens is None else max_tokens
        if type(limit) is not int or not 1 <= limit <= self.args.max_new_tokens:
            raise ValueError(f'max_tokens must be between 1 and {self.args.max_new_tokens}')
        video_kwargs = {}
        if image_path is None and video_path is None:
            messages = [{'role': 'user', 'content': prompt}]
        else:
            messages, video_kwargs = media_messages(
                prompt, image=image_path, video=video_path,
                max_frames=self.args.video_max_frames, max_side=self.args.video_max_side,
            )
        request = {
            'messages': messages, 'video_kwargs': video_kwargs, 'payload': {'max_tokens': limit},
            'received_at': time.perf_counter(), 'concurrent_at_arrival': 1,
        }
        with self._lock:
            self.torch.npu.set_device(self.args.device)
            return self.generate_batch([request])[0]['answer']

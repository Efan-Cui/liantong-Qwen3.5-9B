#!/usr/bin/env python3
"""Repeatable 32GB-oriented benchmark suite for the Ascend inference API."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import statistics
import subprocess
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def find_sample_images(media_root: Path, count: int) -> list[str]:
    base = media_root / 'data_new_5' / 'classification' / 'images' / 'test'
    if not base.exists():
        base = media_root
    images = sorted(
        str(p) for p in base.rglob('*')
        if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png')
    )
    if not images:
        raise RuntimeError(f'No test images found under {base}')
    return [images[i % len(images)] for i in range(count)]


def poll_npu_smi():
    try:
        res = subprocess.run(['npu-smi', 'info'], capture_output=True, text=True, timeout=3, check=False)
        if res.returncode != 0:
            return None
        from serve.monitor_inference import parse_npu_smi_output
        devs = parse_npu_smi_output(res.stdout)
        if not devs:
            return None
        d = devs[0]
        return {
            'aicore_pct': d['aicore_pct'],
            'hbm_used_mb': d['hbm_used_mb'],
            'hbm_total_mb': d['hbm_total_mb'],
            'temp_c': d['temp_c'],
            'power_w': d['power_w'],
        }
    except Exception:
        return None


class NpuMonitor:
    def __init__(self, interval=0.3):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            snap = poll_npu_smi()
            if snap:
                self.samples.append(snap)
            self._stop.wait(self.interval)

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def summary(self):
        if not self.samples:
            return {'peak_hbm_mb': None, 'avg_aicore_pct': None, 'peak_aicore_pct': None}
        return {
            'peak_hbm_mb': max(s['hbm_used_mb'] for s in self.samples),
            'peak_hbm_gib': round(max(s['hbm_used_mb'] for s in self.samples) / 1024.0, 2),
            'avg_aicore_pct': round(sum(s['aicore_pct'] for s in self.samples) / len(self.samples), 1),
            'peak_aicore_pct': max(s['aicore_pct'] for s in self.samples),
        }


def percentile(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return ordered[f]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def post_infer(url: str, payload: dict, timeout: float = 300.0):
    started = time.perf_counter()
    req = Request(
        url.rstrip('/') + '/infer',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    try:
        with urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode('utf-8', errors='replace')
            return {'ok': True, 'status': resp.status, 'answer': text, 'elapsed_s': time.perf_counter() - started}
    except HTTPError as exc:
        body = exc.read().decode('utf-8', errors='replace')
        return {'ok': False, 'status': exc.code, 'error': body, 'elapsed_s': time.perf_counter() - started}
    except (URLError, TimeoutError, OSError) as exc:
        return {'ok': False, 'status': 0, 'error': str(exc), 'elapsed_s': time.perf_counter() - started}


def post_sse_chat(url: str, payload: dict, timeout: float = 300.0):
    started = time.perf_counter()
    first_chunk_at = None
    chunks = []
    req = Request(
        url.rstrip('/') + '/v1/chat/completions',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    try:
        with urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode('utf-8', errors='replace').strip()
                if not line.startswith('data:'):
                    continue
                data_str = line[5:].strip()
                if data_str == '[DONE]':
                    break
                obj = json.loads(data_str)
                if 'error' in obj:
                    return {'ok': False, 'status': 500, 'error': str(obj['error']), 'elapsed_s': time.perf_counter() - started}
                delta = obj.get('choices', [{}])[0].get('delta', {}).get('content', '')
                if delta:
                    if first_chunk_at is None:
                        first_chunk_at = time.perf_counter()
                    chunks.append(delta)
            end = time.perf_counter()
            return {
                'ok': True,
                'status': 200,
                'answer': ''.join(chunks),
                'ttft_s': (first_chunk_at - started) if first_chunk_at else (end - started),
                'elapsed_s': end - started,
                'chunk_count': len(chunks),
            }
    except HTTPError as exc:
        return {'ok': False, 'status': exc.code, 'error': exc.read().decode('utf-8', errors='replace'),
                'elapsed_s': time.perf_counter() - started}
    except Exception as exc:
        return {'ok': False, 'status': 0, 'error': str(exc), 'elapsed_s': time.perf_counter() - started}


def run_scenario(name, url, tasks, concurrency, tokenizer, timeout=300.0, tag_fn=None):
    results = []
    with NpuMonitor() as mon:
        wall_start = time.perf_counter()
        if concurrency <= 1:
            for idx, payload in enumerate(tasks):
                r = post_infer(url, payload, timeout=timeout)
                r['idx'] = idx
                r['tag'] = tag_fn(idx) if tag_fn else 'default'
                results.append(r)
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futs = {pool.submit(post_infer, url, payload, timeout): idx for idx, payload in enumerate(tasks)}
                for fut in as_completed(futs):
                    idx = futs[fut]
                    r = fut.result()
                    r['idx'] = idx
                    r['tag'] = tag_fn(idx) if tag_fn else 'default'
                    results.append(r)
        wall_s = time.perf_counter() - wall_start

    ok_rows = [r for r in results if r['ok']]
    latencies = [r['elapsed_s'] for r in ok_rows]
    total_tokens = 0
    for r in ok_rows:
        toks = len(tokenizer.encode(r['answer'], add_special_tokens=False))
        r['tokens'] = toks
        total_tokens += toks

    summary = {
        'name': name,
        'total_requests': len(tasks),
        'concurrency': concurrency,
        'succeeded': len(ok_rows),
        'failed': len(tasks) - len(ok_rows),
        'wall_s': round(wall_s, 3),
        'throughput_req_s': round(len(ok_rows) / max(wall_s, 1e-6), 3),
        'total_output_tokens': total_tokens,
        'throughput_tok_s': round(total_tokens / max(wall_s, 1e-6), 2),
        'e2e_avg_s': round(statistics.mean(latencies), 3) if latencies else None,
        'e2e_p50_s': round(percentile(latencies, 50), 3) if latencies else None,
        'e2e_p95_s': round(percentile(latencies, 95), 3) if latencies else None,
        'e2e_max_s': round(max(latencies), 3) if latencies else None,
        'npu': mon.summary(),
        'errors': [r.get('error', '')[:200] for r in results if not r['ok']][:5],
    }
    if tag_fn:
        by_tag = {}
        for tag in sorted({r['tag'] for r in results}):
            t_rows = [r for r in ok_rows if r['tag'] == tag]
            t_lats = [r['elapsed_s'] for r in t_rows]
            by_tag[tag] = {
                'succeeded': len(t_rows),
                'e2e_avg_s': round(statistics.mean(t_lats), 3) if t_lats else None,
                'e2e_p50_s': round(percentile(t_lats, 50), 3) if t_lats else None,
                'e2e_p95_s': round(percentile(t_lats, 95), 3) if t_lats else None,
            }
        summary['by_tag'] = by_tag
    if ok_rows:
        sample = sorted(ok_rows, key=lambda x: x['idx'])[0]
        summary['sample_answer_preview'] = sample['answer'][:200]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--media-root', type=Path, default=Path('/data/quant/data'))
    parser.add_argument('--video', default='/data/quant/data/video/N1cdUjctpG8.mp4')
    parser.add_argument('--model-dir', default='/data/quant/model/base')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--test-sse', action='store_true')
    parser.add_argument('--high-load', action='store_true')
    args = parser.parse_args()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    images = find_sample_images(args.media_root, 64)

    # Video CPU decode microbenchmark
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from serve.video_input import load_video
    t0 = time.perf_counter()
    frames, meta = load_video(Path(args.video))
    decode_s = time.perf_counter() - t0

    # Warmup 1 image + 1 video
    post_infer(args.url, {'image_path': images[0], 'prompt': '用一句话简要描述这张图片。'})
    post_infer(args.url, {'video_path': args.video, 'prompt': 'Briefly describe this video in one sentence.'})

    scenarios = []
    # 1. Single image latency (5 sequential)
    scenarios.append(run_scenario(
        'single_image_seq5', args.url,
        [{'image_path': images[i], 'prompt': '请详细描述图片中的主要目标、环境和动作。'} for i in range(5)],
        concurrency=1, tokenizer=tokenizer,
    ))
    # 2. Single video latency (3 sequential)
    scenarios.append(run_scenario(
        'single_video_seq3', args.url,
        [{'video_path': args.video, 'prompt': 'Describe what is happening in this video in detail.'} for _ in range(3)],
        concurrency=1, tokenizer=tokenizer,
    ))
    # 3. Concurrent 16 images
    scenarios.append(run_scenario(
        'concurrent_image_16', args.url,
        [{'image_path': images[i], 'prompt': '请详细描述图片中的主要目标、环境和动作。'} for i in range(16)],
        concurrency=16, tokenizer=tokenizer,
    ))
    # 4. Concurrent 32 images
    scenarios.append(run_scenario(
        'concurrent_image_32', args.url,
        [{'image_path': images[i], 'prompt': '请详细描述图片中的主要目标、环境和动作。'} for i in range(32)],
        concurrency=32, tokenizer=tokenizer,
    ))
    # 5. Concurrent 8 videos
    scenarios.append(run_scenario(
        'concurrent_video_8', args.url,
        [{'video_path': args.video, 'prompt': 'Describe what is happening in this video in detail.'} for _ in range(8)],
        concurrency=8, tokenizer=tokenizer,
    ))
    # 6. Mixed long & short (8 short image + 4 long image + 4 video = 16 concurrent)
    mixed_tasks = (
        [{'image_path': images[i], 'prompt': '图中有工人吗？只回答“是”或“否”。'} for i in range(8)]
        + [{'image_path': images[8 + i], 'prompt': '请分条详细描述图片中的所有物体、人物动作、安全隐患与场景背景，不少于120字。'} for i in range(4)]
        + [{'video_path': args.video, 'prompt': 'Describe what is happening in this video in detail.'} for _ in range(4)]
    )
    def mixed_tag(idx):
        if idx < 8:
            return 'short_image'
        if idx < 12:
            return 'long_image'
        return 'video'
    scenarios.append(run_scenario(
        'mixed_long_short_16', args.url, mixed_tasks,
        concurrency=16, tokenizer=tokenizer, tag_fn=mixed_tag,
    ))

    if args.high_load:
        scenarios.append(run_scenario(
            'concurrent_image_64', args.url,
            [{'image_path': images[i], 'prompt': '请详细描述图片中的主要目标、环境和动作。'} for i in range(64)],
            concurrency=64, tokenizer=tokenizer,
        ))
        scenarios.append(run_scenario(
            'concurrent_video_16', args.url,
            [{'video_path': args.video, 'prompt': 'Describe what is happening in this video in detail.'} for _ in range(16)],
            concurrency=16, tokenizer=tokenizer,
        ))

    sse_result = None
    if args.test_sse:
        sse_result = post_sse_chat(args.url, {
            'model': 'qwen3.5-9b-quant',
            'messages': [{'role': 'user', 'content': '请用三句话介绍工业安全生产巡检的重点。'}],
            'max_tokens': 128,
            'stream': True,
        })

    report = {
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'video_cpu_decode': {
            'video': args.video,
            'frames_shape': list(frames.shape),
            'decode_seconds': round(decode_s, 3),
        },
        'scenarios': scenarios,
        'sse_check': sse_result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

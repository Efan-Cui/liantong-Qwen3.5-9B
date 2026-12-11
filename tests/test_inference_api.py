"""Unit tests for the Ascend inference API, 32GB scheduler, SSE streaming, and monitoring."""

import asyncio
import base64
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from serve.monitor_inference import (
    evaluate_alerts,
    format_pretty_line,
    parse_npu_smi_output,
    parse_prometheus_metrics,
)
from serve.serve_ascend import (
    LatencyHistogram,
    ServiceState,
    create_app,
    normalize_messages,
    parse_args,
    parse_batch_buckets,
    split_group_by_budget,
)


class TestArgs:
    backend = 'ascend'
    model = '/tmp/model'
    adapter = '/tmp/adapter'
    device = 'npu:0'
    attention = 'sdpa'
    memory_profile = '32g'
    memory_limit_gb = None
    ascend_gdn = False
    ascend_decode_graph = False
    warmup = False
    min_pixels = 16384
    max_pixels = 458752
    video_max_frames = 32
    video_max_side = 768
    max_new_tokens = 64
    max_batch_size = 4
    max_image_batch_size = 4
    max_video_batch_size = 2
    batch_buckets = '1,2,4'
    max_cached_graphs = 4
    max_graph_cache_gb = 5.5
    vision_chunk_tokens = 8192
    max_batch_tokens = 24576
    batch_wait_ms = 5
    max_queue_size = 16
    prep_workers = 4
    request_timeout = 10.0
    media_root = Path('/tmp')
    archive = False
    archive_dir = None
    served_model_name = 'test-model'


async def asgi_request(app, method: str, path: str, body: bytes = b'', headers: dict | None = None):
    """Minimal dependency-free ASGI runner so unit tests work even without httpx."""
    raw_headers = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    scope = {
        'type': 'http',
        'asgi': {'version': '3.0'},
        'http_version': '1.1',
        'method': method.upper(),
        'scheme': 'http',
        'path': path,
        'raw_path': path.encode(),
        'query_string': b'',
        'headers': raw_headers,
        'client': ('127.0.0.1', 12345),
        'server': ('127.0.0.1', 8000),
    }
    sent = False
    response_done = asyncio.Event()
    status_code = 500
    resp_headers = {}
    resp_chunks = []

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {'type': 'http.request', 'body': body, 'more_body': False}
        await response_done.wait()
        return {'type': 'http.disconnect'}

    async def send(message):
        nonlocal status_code
        if message['type'] == 'http.response.start':
            status_code = message['status']
            for k, v in message.get('headers', []):
                resp_headers[k.decode().lower()] = v.decode()
        elif message['type'] == 'http.response.body':
            chunk = message.get('body', b'')
            if chunk:
                resp_chunks.append(chunk)
            if not message.get('more_body', False):
                response_done.set()

    await app(scope, receive, send)
    return status_code, resp_headers, b''.join(resp_chunks)


async def run_with_lifespan(app, coro_fn):
    """Start FastAPI lifespan, run async test callback, then shut down cleanly."""
    startup_done = asyncio.Event()
    shutdown_trigger = asyncio.Event()
    shutdown_done = asyncio.Event()

    async def receive():
        if not startup_done.is_set():
            return {'type': 'lifespan.startup'}
        await shutdown_trigger.wait()
        return {'type': 'lifespan.shutdown'}

    async def send(message):
        if message['type'] == 'lifespan.startup.complete':
            startup_done.set()
        elif message['type'] == 'lifespan.shutdown.complete':
            shutdown_done.set()

    lifespan_task = asyncio.create_task(app({'type': 'lifespan', 'asgi': {'version': '3.0'}}, receive, send))
    await startup_done.wait()
    try:
        return await coro_fn(app)
    finally:
        shutdown_trigger.set()
        await shutdown_done.wait()
        await lifespan_task


class NormalizeMessagesTests(unittest.TestCase):
    def test_accepts_text_message(self):
        messages, video_kwargs, saved = normalize_messages([{'role': 'user', 'content': 'Describe this.'}])
        self.assertEqual(messages, [{'role': 'user', 'content': 'Describe this.'}])
        self.assertEqual(video_kwargs, {})
        self.assertEqual(saved, [])

    def test_decodes_base64_image_data_url(self):
        image = Image.new('RGB', (2, 2), color='red')
        buffer = BytesIO()
        image.save(buffer, format='PNG')
        encoded = base64.b64encode(buffer.getvalue()).decode()
        messages, _, _ = normalize_messages([{
            'role': 'user',
            'content': [{'type': 'text', 'text': 'What is shown?'}, {
                'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{encoded}'}}],
        }])
        self.assertEqual(messages[0]['content'][0], {'type': 'text', 'text': 'What is shown?'})
        self.assertIsInstance(messages[0]['content'][1]['image'], Image.Image)

    def test_rejects_remote_image_and_video_url(self):
        with self.assertRaisesRegex(ValueError, 'base64 data URL'):
            normalize_messages([{
                'role': 'user',
                'content': [{'type': 'image_url', 'image_url': {'url': 'https://example.test/image.png'}}],
            }])
        with self.assertRaisesRegex(ValueError, 'Remote video URLs'):
            normalize_messages([{
                'role': 'user',
                'content': [{'type': 'video_url', 'video_url': {'url': 'https://example.test/a.mp4'}}],
            }])

    def test_requires_user_message(self):
        with self.assertRaisesRegex(ValueError, 'user message'):
            normalize_messages([{'role': 'assistant', 'content': 'Hi'}])


class SchedulerAndProfileTests(unittest.TestCase):
    def test_memory_profile_defaults_32g_and_64g(self):
        args32 = parse_args(['--memory-profile', '32g'])
        self.assertEqual(args32.max_image_batch_size, 64)
        self.assertEqual(args32.max_video_batch_size, 16)
        self.assertEqual(parse_batch_buckets(args32.batch_buckets), (1, 2, 4, 8, 16, 32, 48, 64))
        self.assertEqual(args32.vision_chunk_tokens, 16384)
        self.assertEqual(args32.max_batch_tokens, 65536)

        args64 = parse_args(['--memory-profile', '64g', '--max-image-batch-size', '48'])
        self.assertEqual(args64.max_image_batch_size, 48)
        self.assertEqual(args64.max_video_batch_size, 32)

    def test_split_group_by_token_budget(self):
        group = [
            {'prompt_tokens': 2000, 'payload': {'max_tokens': 512}},
            {'prompt_tokens': 2000, 'payload': {'max_tokens': 512}},
            {'prompt_tokens': 2000, 'payload': {'max_tokens': 512}},
        ]
        # Budget 5500 allows 2 items (2 * 2512 = 5024) but not 3 (3 * 2512 = 7536).
        batches = split_group_by_budget(group, max_items=8, max_batch_tokens=5500, default_max_tokens=512)
        self.assertEqual([len(b) for b in batches], [2, 1])

    def test_oom_split_retry_recovers_batch(self):
        state = ServiceState(TestArgs())
        calls = []

        def flaky_generate(batch):
            calls.append(len(batch))
            if len(batch) > 1:
                raise RuntimeError('NPU out of memory')
            return [{'answer': f'ok-{batch[0]["id"]}'}]

        state.generate_batch = flaky_generate
        batch = [{'id': 1}, {'id': 2}, {'id': 3}]
        outputs = state._execute_batch_with_oom_retry(batch)
        self.assertEqual([o['answer'] for o in outputs], ['ok-1', 'ok-2', 'ok-3'])
        self.assertGreaterEqual(state.oom_retries, 2)
        self.assertIn(3, calls)
        self.assertIn(1, calls)


class ApiRoutesTests(unittest.TestCase):
    def test_health_metrics_chat_and_sse_streaming(self):
        args = TestArgs()

        def fake_generate(self_state, batch):
            results = []
            for item in batch:
                res = {
                    'answer': '你好世界',
                    'prompt_tokens': 5,
                    'completion_tokens': 4,
                    'finish_reason': 'stop',
                    'first_token_seconds': 0.05,
                    'end_to_end_seconds': 0.12,
                    'average_tps': 50.0,
                    'concurrent_at_arrival': 1,
                    'batch_size': len(batch),
                    'generation_seconds': 0.10,
                    'batch_output_tokens': 4,
                    'batch_tps': 40.0,
                    'batch_seconds': 0.10,
                }
                sq = item.get('stream_queue')
                loop = item.get('loop')
                if sq is not None and loop is not None:
                    loop.call_soon_threadsafe(sq.put_nowait, {'delta': '你好'})
                    loop.call_soon_threadsafe(sq.put_nowait, {'delta': '世界'})
                    loop.call_soon_threadsafe(sq.put_nowait, {'done': True, 'finish_reason': 'stop', 'result': res})
                results.append(res)
            with self_state.metrics_lock:
                self_state.tokens_generated_total += 4 * len(batch)
                self_state.ttft_histogram.observe(0.05)
                self_state.e2e_histogram.observe(0.12)
            return results

        async def scenario(app):
            st, _, body = await asgi_request(app, 'GET', '/health')
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(body)['memory_profile'], '32g')

            # Standard chat completion
            payload = json.dumps({'messages': [{'role': 'user', 'content': 'hello'}]}).encode()
            st, _, body = await asgi_request(app, 'POST', '/v1/chat/completions', body=payload,
                                             headers={'Content-Type': 'application/json'})
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(body)['choices'][0]['message']['content'], '你好世界')

            # SSE streaming completion
            sse_payload = json.dumps({'messages': [{'role': 'user', 'content': 'hello'}], 'stream': True}).encode()
            st, hdrs, body = await asgi_request(app, 'POST', '/v1/chat/completions', body=sse_payload,
                                                headers={'Content-Type': 'application/json'})
            self.assertEqual(st, 200)
            self.assertIn('text/event-stream', hdrs.get('content-type', ''))
            text = body.decode('utf-8')
            self.assertIn('"content": "你好"', text)
            self.assertIn('"content": "世界"', text)
            self.assertIn('data: [DONE]', text)

            # Reject max_tokens above cap
            bad = json.dumps({'max_tokens': 65, 'messages': [{'role': 'user', 'content': 'hi'}]}).encode()
            st, _, _ = await asgi_request(app, 'POST', '/v1/chat/completions', body=bad,
                                          headers={'Content-Type': 'application/json'})
            self.assertEqual(st, 400)

            # Metrics include histograms & tokens
            st, _, mbody = await asgi_request(app, 'GET', '/metrics')
            self.assertEqual(st, 200)
            mtext = mbody.decode('utf-8')
            self.assertIn('inference_tokens_generated_total 8', mtext)
            self.assertIn('inference_e2e_seconds_bucket{le="0.25"}', mtext)

        with patch.object(ServiceState, 'initialize', lambda s: setattr(s, 'ready', True)), \
             patch.object(ServiceState, 'generate_batch', fake_generate):
            asyncio.run(run_with_lifespan(create_app(args), scenario))

    def test_overload_returns_429(self):
        args = TestArgs()
        args.max_queue_size = 0

        async def scenario(app):
            payload = json.dumps({'messages': [{'role': 'user', 'content': 'hi'}]}).encode()
            st, hdrs, _ = await asgi_request(app, 'POST', '/v1/chat/completions', body=payload,
                                             headers={'Content-Type': 'application/json'})
            self.assertEqual(st, 429)
            self.assertEqual(hdrs.get('retry-after'), '2')

        with patch.object(ServiceState, 'initialize', lambda s: setattr(s, 'ready', True)):
            asyncio.run(run_with_lifespan(create_app(args), scenario))

    def test_daily_archiving_saves_media_and_qa_logs(self):
        with TemporaryDirectory() as tmp:
            args = TestArgs()
            args.archive = True
            args.archive_dir = Path(tmp)

            def fake_generate(self_state, batch):
                res_list = []
                for item in batch:
                    res = {
                        'answer': '归档测试回答',
                        'prompt_tokens': 4,
                        'completion_tokens': 6,
                        'finish_reason': 'stop',
                        'first_token_seconds': 0.04,
                        'end_to_end_seconds': 0.10,
                        'average_tps': 60.0,
                        'concurrent_at_arrival': 1,
                        'batch_size': len(batch),
                        'generation_seconds': 0.08,
                    }
                    sq = item.get('stream_queue')
                    loop = item.get('loop')
                    if sq is not None and loop is not None:
                        loop.call_soon_threadsafe(sq.put_nowait, {'delta': '归档测试回答'})
                        loop.call_soon_threadsafe(sq.put_nowait, {'done': True, 'finish_reason': 'stop', 'result': res})
                    res_list.append(res)
                return res_list

            img = Image.new('RGB', (4, 4), color='blue')
            buf = BytesIO()
            img.save(buf, format='PNG')
            png_bytes = buf.getvalue()
            boundary = '----TestBoundary123'
            multipart = (
                f'--{boundary}\r\n'
                'Content-Disposition: form-data; name="prompt"\r\n\r\n'
                '这张图是什么\r\n'
                f'--{boundary}\r\n'
                'Content-Disposition: form-data; name="file"; filename="demo.png"\r\n'
                'Content-Type: image/png\r\n\r\n'
            ).encode('utf-8') + png_bytes + f'\r\n--{boundary}--\r\n'.encode('utf-8')

            async def scenario(app):
                st, _, body = await asgi_request(
                    app, 'POST', '/infer/upload', body=multipart,
                    headers={'Content-Type': f'multipart/form-data; boundary={boundary}'},
                )
                self.assertEqual(st, 200)
                self.assertEqual(body.decode('utf-8'), '归档测试回答')

                sse_payload = json.dumps({'messages': [{'role': 'user', 'content': '流式归档测试'}], 'stream': True}).encode()
                st, _, _ = await asgi_request(
                    app, 'POST', '/v1/chat/completions', body=sse_payload,
                    headers={'Content-Type': 'application/json'},
                )
                self.assertEqual(st, 200)

            with patch.object(ServiceState, 'initialize', lambda s: setattr(s, 'ready', True)), \
                 patch.object(ServiceState, 'generate_batch', fake_generate):
                asyncio.run(run_with_lifespan(create_app(args), scenario))

            day_dirs = [p for p in Path(tmp).iterdir() if p.is_dir()]
            self.assertEqual(len(day_dirs), 1)
            day_dir = day_dirs[0]
            media_files = list((day_dir / 'media').glob('*_demo.png'))
            self.assertEqual(len(media_files), 1)
            self.assertEqual(media_files[0].read_bytes(), png_bytes)
            qa_lines = [json.loads(line) for line in (day_dir / 'qa_log.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(len(qa_lines), 2)
            self.assertEqual(qa_lines[0]['answer'], '归档测试回答')
            self.assertEqual(qa_lines[0]['archived_media'], str(media_files[0]))
            self.assertEqual(qa_lines[1]['prompt'], '流式归档测试')
            self.assertTrue(qa_lines[1]['stream'])


class MonitorParsingTests(unittest.TestCase):
    SAMPLE_NPU_SMI = """
+------------------------------------------------------------------------------------------------+
| npu-smi 25.2.1                   Version: 25.2.1                                               |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 4     910B2               | OK            | 135.2       33                0    / 0             |
| 0                         | 0000:81:00.0  | 62          0    / 0          18940/ 65536         |
+===========================+===============+====================================================+
"""

    def test_parse_npu_smi_and_alerts(self):
        devices = parse_npu_smi_output(self.SAMPLE_NPU_SMI)
        self.assertEqual(len(devices), 1)
        d = devices[0]
        self.assertEqual(d['npu_id'], 4)
        self.assertEqual(d['name'], '910B2')
        self.assertEqual(d['aicore_pct'], 62)
        self.assertEqual(d['hbm_used_mb'], 18940)
        self.assertEqual(d['hbm_total_mb'], 65536)
        self.assertEqual(d['temp_c'], 33)
        self.assertAlmostEqual(d['power_w'], 135.2)

        record = {
            'timestamp': '2026-12-11T10:30:00+08:00',
            'health': {'status': 'ok'},
            'metrics_summary': {'inflight': 4, 'queue_depth': 70, 'e2e_p50_s': 1.2, 'e2e_p95_s': 3.4},
            'interval_rates': {'qps': 2.5, 'tps': 180.0, 'error_rate_pct': 10.0, 'oom_retries_delta': 1},
            'npu_devices': devices,
        }
        thresholds = {'hbm_pct': 88.0, 'hbm_mb': 18000, 'temp_c': 80, 'error_rate_pct': 5.0, 'queue_depth': 64}
        alerts = evaluate_alerts(record, thresholds)
        codes = {a['code'] for a in alerts}
        self.assertEqual(codes, {'QUEUE_BACKLOG', 'HIGH_ERROR_RATE', 'OOM_SPLIT_RETRY', 'HBM_MB_HIGH'})
        pretty = format_pretty_line({**record, 'alerts': alerts})
        self.assertIn('HBM=18940/65536MB', pretty)
        self.assertIn('AICore=62%', pretty)

    def test_parse_prometheus_histogram(self):
        hist = LatencyHistogram((0.5, 1.0, 2.0))
        for v in (0.2, 0.4, 0.8, 1.5):
            hist.observe(v)
        sample = '\n'.join([
            'inference_requests_total{status="200"} 4',
            'inference_requests_in_flight 1',
            'inference_queue_depth 0',
            'inference_tokens_generated_total 200',
            *hist.render('inference_e2e_seconds', 'e2e'),
        ])
        parsed = parse_prometheus_metrics(sample)
        self.assertEqual(parsed['requests_total'], 4)
        self.assertEqual(parsed['tokens_generated_total'], 200)
        self.assertAlmostEqual(parsed['e2e_p50_s'], 0.5, delta=0.05)


if __name__ == '__main__':
    unittest.main()

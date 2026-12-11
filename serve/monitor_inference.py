"""Poll the Ascend inference service and record structured health, metrics, NPU telemetry, and alerts."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def beijing_now_iso() -> str:
    tz = timezone(timedelta(hours=8), name='Beijing')
    return datetime.now(tz).isoformat(timespec='seconds')


def fetch(url: str, timeout: float):
    with urlopen(url, timeout=timeout) as response:
        return response.status, response.read().decode(errors='replace')


def parse_npu_smi_output(text: str) -> list[dict]:
    """Parse structured per-chip telemetry from `npu-smi info` output."""
    lines = text.splitlines()
    devices = []
    pending = None
    header_re = re.compile(
        r'^\|\s*(\d+)\s+([A-Za-z0-9_.-]+)\s*\|\s*(\S+)\s*\|\s*([0-9.]+|NA)\s+(\d+|NA)\s+'
    )
    chip_re = re.compile(
        r'^\|\s*(\d+)\s*\|\s*([0-9a-fA-F:.]+)\s*\|\s*(\d+|NA)\s+(\d+|NA)\s*/\s*(\d+|NA)\s+(\d+|NA)\s*/\s*(\d+|NA)\s*\|'
    )
    for line in lines:
        hm = header_re.match(line)
        if hm:
            pending = {
                'npu_id': int(hm.group(1)),
                'name': hm.group(2),
                'health': hm.group(3),
                'power_w': None if hm.group(4) == 'NA' else float(hm.group(4)),
                'temp_c': None if hm.group(5) == 'NA' else int(hm.group(5)),
            }
            continue
        cm = chip_re.match(line)
        if cm and pending is not None:
            aicore = None if cm.group(3) == 'NA' else int(cm.group(3))
            hbm_used = None if cm.group(6) == 'NA' else int(cm.group(6))
            hbm_total = None if cm.group(7) == 'NA' else int(cm.group(7))
            devices.append({
                **pending,
                'chip_id': int(cm.group(1)),
                'bus_id': cm.group(2),
                'aicore_pct': aicore,
                'hbm_used_mb': hbm_used,
                'hbm_total_mb': hbm_total,
                'hbm_used_pct': round(hbm_used * 100.0 / hbm_total, 2)
                if (hbm_used is not None and hbm_total) else None,
            })
            pending = None
    return devices


def parse_prometheus_metrics(text: str) -> dict:
    """Parse key counters, gauges, and histograms from /metrics text."""
    gauges = {}
    requests_by_status = {}
    duration_by_status = {}
    histograms = {}

    line_re = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+eE0-9.]+|NaN|Inf|\+Inf)$')
    label_re = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"')

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#'):
            continue
        m = line_re.match(line)
        if not m:
            continue
        name, raw_labels, raw_val = m.groups()
        try:
            val = float(raw_val)
        except ValueError:
            continue
        labels = dict(label_re.findall(raw_labels or ''))
        if name == 'inference_requests_total' and 'status' in labels:
            requests_by_status[labels['status']] = int(val)
        elif name == 'inference_request_duration_seconds_sum' and 'status' in labels:
            duration_by_status[labels['status']] = val
        elif name.endswith('_bucket') and 'le' in labels:
            base = name[:-7]
            le = float('inf') if labels['le'] == '+Inf' else float(labels['le'])
            histograms.setdefault(base, []).append((le, val))
        elif not labels:
            gauges[name] = val

    def hist_quantile(buckets, q):
        if not buckets:
            return None
        ordered = sorted(buckets, key=lambda x: x[0])
        total = ordered[-1][1]
        if total <= 0:
            return None
        target = total * q
        prev_bound, prev_count = 0.0, 0.0
        for bound, count in ordered:
            if count >= target:
                if bound == float('inf'):
                    return round(prev_bound, 3)
                span = max(count - prev_count, 1e-9)
                frac = (target - prev_count) / span
                return round(prev_bound + (bound - prev_bound) * frac, 3)
            prev_bound, prev_count = bound, count
        return None

    total_reqs = sum(requests_by_status.values())
    error_reqs = sum(c for code, c in requests_by_status.items() if not code.startswith('2'))
    return {
        'requests_total': total_reqs,
        'errors_total': error_reqs,
        'requests_by_status': requests_by_status,
        'duration_sum_s': round(sum(duration_by_status.values()), 3),
        'inflight': int(gauges.get('inference_requests_in_flight', 0)),
        'queue_depth': int(gauges.get('inference_queue_depth', 0)),
        'tokens_generated_total': int(gauges.get('inference_tokens_generated_total', 0)),
        'batches_total': int(gauges.get('inference_batches_total', 0)),
        'graph_captures': int(gauges.get('inference_decode_graph_captures_total', 0)),
        'graph_replays': int(gauges.get('inference_decode_graph_replays_total', 0)),
        'oom_retries': int(gauges.get('inference_oom_retries_total', 0)),
        'uptime_seconds': round(gauges.get('inference_service_uptime_seconds', 0.0), 1),
        'ttft_p50_s': hist_quantile(histograms.get('inference_ttft_seconds'), 0.50),
        'ttft_p95_s': hist_quantile(histograms.get('inference_ttft_seconds'), 0.95),
        'e2e_p50_s': hist_quantile(histograms.get('inference_e2e_seconds'), 0.50),
        'e2e_p95_s': hist_quantile(histograms.get('inference_e2e_seconds'), 0.95),
    }


def evaluate_alerts(record: dict, thresholds: dict) -> list[dict]:
    """Evaluate operational alert rules against a single monitoring snapshot."""
    alerts = []
    health = record.get('health')
    if not isinstance(health, dict) or health.get('status') != 'ok':
        alerts.append({'level': 'critical', 'code': 'SERVICE_UNHEALTHY', 'message': 'Inference /health unavailable'})

    summary = record.get('metrics_summary') or {}
    interval = record.get('interval_rates') or {}
    if summary.get('queue_depth', 0) >= thresholds['queue_depth']:
        alerts.append({
            'level': 'warning',
            'code': 'QUEUE_BACKLOG',
            'message': f"Queue depth {summary['queue_depth']} >= {thresholds['queue_depth']}",
        })
    err_rate = interval.get('error_rate_pct')
    if err_rate is not None and err_rate >= thresholds['error_rate_pct']:
        alerts.append({
            'level': 'warning',
            'code': 'HIGH_ERROR_RATE',
            'message': f"Interval error rate {err_rate:.1f}% >= {thresholds['error_rate_pct']}%",
        })
    if interval.get('oom_retries_delta', 0) > 0:
        alerts.append({
            'level': 'warning',
            'code': 'OOM_SPLIT_RETRY',
            'message': f"Detected {interval['oom_retries_delta']} OOM split-retry event(s)",
        })

    for dev in record.get('npu_devices') or []:
        if dev.get('health') and dev['health'].upper() != 'OK':
            alerts.append({
                'level': 'critical',
                'code': 'NPU_UNHEALTHY',
                'message': f"NPU {dev['npu_id']} health={dev['health']}",
            })
        hbm_pct = dev.get('hbm_used_pct')
        hbm_used_mb = dev.get('hbm_used_mb')
        if thresholds.get('hbm_mb') and hbm_used_mb is not None and hbm_used_mb >= thresholds['hbm_mb']:
            alerts.append({
                'level': 'warning',
                'code': 'HBM_MB_HIGH',
                'message': f"NPU {dev['npu_id']} HBM {hbm_used_mb} MiB >= {thresholds['hbm_mb']} MiB",
            })
        elif hbm_pct is not None and hbm_pct >= thresholds['hbm_pct']:
            alerts.append({
                'level': 'warning',
                'code': 'HBM_PCT_HIGH',
                'message': f"NPU {dev['npu_id']} HBM {hbm_pct:.1f}% >= {thresholds['hbm_pct']}%",
            })
        temp_c = dev.get('temp_c')
        if temp_c is not None and temp_c >= thresholds['temp_c']:
            alerts.append({
                'level': 'warning',
                'code': 'NPU_TEMP_HIGH',
                'message': f"NPU {dev['npu_id']} temp {temp_c}C >= {thresholds['temp_c']}C",
            })
    return alerts


def format_pretty_line(record: dict) -> str:
    ts = record['timestamp']
    health = record.get('health')
    status = health.get('status', 'down') if isinstance(health, dict) else 'down'
    s = record.get('metrics_summary') or {}
    r = record.get('interval_rates') or {}
    devs = record.get('npu_devices') or []
    if devs:
        d = devs[0]
        npu_str = (
            f"HBM={d.get('hbm_used_mb')}/{d.get('hbm_total_mb')}MB({d.get('hbm_used_pct')}%) "
            f"AICore={d.get('aicore_pct')}% Temp={d.get('temp_c')}C Pwr={d.get('power_w')}W"
        )
    else:
        npu_str = 'NPU=N/A'
    p50 = s.get('e2e_p50_s')
    p95 = s.get('e2e_p95_s')
    lat_str = f"E2E_P50={p50}s P95={p95}s" if p50 is not None else 'E2E=N/A'
    alerts = record.get('alerts') or []
    alert_str = f" ALERTS={[a['code'] for a in alerts]}" if alerts else ' OK'
    return (
        f"[{ts}] status={status} inflight={s.get('inflight', 0)} queue={s.get('queue_depth', 0)} "
        f"qps={r.get('qps', 0.0):.2f} tps={r.get('tps', 0.0):.1f} {lat_str} | {npu_str} |{alert_str}"
    )


def send_webhook(url: str, payload: dict, timeout: float):
    req = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    with urlopen(req, timeout=timeout):
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--interval', type=float, default=15)
    parser.add_argument('--timeout', type=float, default=5)
    parser.add_argument('--log-file')
    parser.add_argument('--archive-dir', type=Path,
                        default=Path('/data/quant/serve_data'),
                        help='Daily archive root; writes <archive-dir>/YYYY-MM-DD/monitor.jsonl when --log-file is omitted')
    parser.add_argument('--no-archive', action='store_true',
                        help='Disable automatic daily monitor.jsonl archiving when --log-file is not set')
    parser.add_argument('--pretty', action='store_true', help='Print concise human-readable status lines to stdout')
    parser.add_argument('--include-raw', action='store_true', help='Include raw /metrics and npu-smi text in JSON output')
    parser.add_argument('--once', action='store_true', help='Collect one sample and exit')
    parser.add_argument('--alert-hbm-pct', type=float, default=88.0)
    parser.add_argument('--alert-hbm-mb', type=float, default=0.0,
                        help='Optional absolute HBM MiB alert threshold (e.g. 27648 for 27 GiB on 910B4/32G)')
    parser.add_argument('--alert-temp-c', type=int, default=80)
    parser.add_argument('--alert-error-rate', type=float, default=5.0)
    parser.add_argument('--alert-queue-depth', type=int, default=64)
    parser.add_argument('--alert-webhook', default=None)
    parser.add_argument('--alert-cooldown', type=float, default=60.0)
    args = parser.parse_args(argv)
    if args.interval <= 0 or args.timeout <= 0:
        parser.error('interval and timeout must be positive')

    thresholds = {
        'hbm_pct': args.alert_hbm_pct,
        'hbm_mb': args.alert_hbm_mb if args.alert_hbm_mb > 0 else None,
        'temp_c': args.alert_temp_c,
        'error_rate_pct': args.alert_error_rate,
        'queue_depth': args.alert_queue_depth,
    }
    log = open(args.log_file, 'a', encoding='utf-8') if args.log_file else None
    daily_archive_root = None if (args.log_file or args.no_archive) else args.archive_dir
    prev_summary = None
    prev_ts = None
    last_webhook_at = 0.0

    try:
        while True:
            now_mono = time.monotonic()
            record = {'timestamp': beijing_now_iso()}
            try:
                status, body = fetch(args.url.rstrip('/') + '/health', args.timeout)
                record['health'] = json.loads(body)
                record['health_http_status'] = status
                _, raw_metrics = fetch(args.url.rstrip('/') + '/metrics', args.timeout)
                summary = parse_prometheus_metrics(raw_metrics)
                record['metrics_summary'] = summary
                if args.include_raw:
                    record['metrics'] = raw_metrics
                if prev_summary is not None and prev_ts is not None:
                    dt = max(now_mono - prev_ts, 1e-6)
                    req_delta = max(0, summary['requests_total'] - prev_summary['requests_total'])
                    err_delta = max(0, summary['errors_total'] - prev_summary['errors_total'])
                    tok_delta = max(0, summary['tokens_generated_total'] - prev_summary['tokens_generated_total'])
                    oom_delta = max(0, summary['oom_retries'] - prev_summary['oom_retries'])
                    record['interval_rates'] = {
                        'seconds': round(dt, 2),
                        'qps': round(req_delta / dt, 3),
                        'tps': round(tok_delta / dt, 2),
                        'requests_delta': req_delta,
                        'errors_delta': err_delta,
                        'error_rate_pct': round(err_delta * 100.0 / req_delta, 2) if req_delta > 0 else 0.0,
                        'oom_retries_delta': oom_delta,
                    }
                else:
                    record['interval_rates'] = {'qps': 0.0, 'tps': 0.0, 'error_rate_pct': 0.0, 'oom_retries_delta': 0}
                prev_summary = summary
                prev_ts = now_mono
            except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                record['health'] = 'unavailable'
                record['error'] = str(exc)

            try:
                result = subprocess.run(['npu-smi', 'info'], check=False, capture_output=True,
                                        text=True, timeout=args.timeout)
                record['npu_smi_exit_code'] = result.returncode
                record['npu_devices'] = parse_npu_smi_output(result.stdout) if result.returncode == 0 else []
                if args.include_raw:
                    record['npu_smi'] = result.stdout[-12000:]
                if result.stderr:
                    record['npu_smi_error'] = result.stderr[-2000:]
            except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
                record['npu_devices'] = []
                record['npu_smi_error'] = str(exc)

            alerts = evaluate_alerts(record, thresholds)
            record['alerts'] = alerts
            if alerts and args.alert_webhook and (now_mono - last_webhook_at) >= args.alert_cooldown:
                try:
                    send_webhook(args.alert_webhook, {'timestamp': record['timestamp'], 'alerts': alerts,
                                                      'npu_devices': record['npu_devices']}, args.timeout)
                    last_webhook_at = now_mono
                except Exception as exc:
                    record['webhook_error'] = str(exc)

            line = json.dumps(record, ensure_ascii=False)
            if args.pretty:
                print(format_pretty_line(record), flush=True)
            else:
                print(line, flush=True)
            if log:
                log.write(line + '\n')
                log.flush()
            elif daily_archive_root is not None:
                day_dir = daily_archive_root / record['timestamp'][:10]
                day_dir.mkdir(parents=True, exist_ok=True)
                with (day_dir / 'monitor.jsonl').open('a', encoding='utf-8') as daily_handle:
                    daily_handle.write(line + '\n')
            if args.once:
                return 0 if not any(a['level'] == 'critical' for a in alerts) else 2
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0
    finally:
        if log:
            log.close()


if __name__ == '__main__':
    raise SystemExit(main())

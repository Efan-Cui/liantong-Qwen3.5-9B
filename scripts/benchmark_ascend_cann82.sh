#!/usr/bin/env bash
set -eo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
limit=${1:-20}
batch_size=${2:-10}
output=${3:-"$project/outputs/ascend-cann82-benchmark-$(date +%Y%m%d-%H%M%S)"}

if [[ ! $limit =~ ^[1-9][0-9]*$ ]] || [[ ! $batch_size =~ ^[1-9][0-9]*$ ]]; then
    echo 'Usage: bash scripts/benchmark_ascend_cann82.sh [limit_per_task=20] [batch_size=10] [output_dir]' >&2
    exit 2
fi
mkdir -p -- "$(dirname -- "$output")"
mkdir -- "$output"

source "$project/scripts/activate_ascend.sh"

common=(
    --allow-base-model-path-change
    --data-root /data/quant/data/data_new_5 --task all --split test
    --prompt-version categories --limit "$limit" --batch-size "$batch_size"
    --device npu:0 --dtype bfloat16 --attention sdpa --no-enable-thinking
    --detection-max-new-tokens 512 --benchmark --execute
)

run() {
    local name=$1
    shift
    python -B -u "$project/test/test_lora.py" "${common[@]}" "$@" --output-dir "$output/$name" \
        2>&1 | tee "$output/$name.log"
}

run fp-bf16 \
    --model /data/quant/fp_model/Qwen3.5-9B \
    --adapter /data/quant/fp_model/checkpoint-18396

run quant-int4-int8-a16 \
    --model /data/quant/model/base \
    --adapter /data/quant/model/adapter \
    --ascend-packed --ascend-gdn --ascend-causal-conv --ascend-decode-graph

python -B - "$output" "$limit" "$batch_size" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
limit = int(sys.argv[2])
batch_size = int(sys.argv[3])
expected_samples = limit * 3
comparison = {}
samples = {}

for name in ('fp-bf16', 'quant-int4-int8-a16'):
    directory = root / name
    report = json.loads((directory / 'benchmark.json').read_text())
    settings = json.loads((directory / 'run.json').read_text())['generation']
    metrics = json.loads((directory / 'metrics.json').read_text())
    invalid = json.loads((directory / 'invalid_predictions.json').read_text())
    rows = [json.loads(line) for line in (directory / 'predictions.jsonl').read_text().splitlines()]
    is_quant = (name != 'fp-bf16')
    if (len(rows) != expected_samples or len({row['id'] for row in rows}) != expected_samples
            or metrics['prediction_records'] != expected_samples
            or report['overall']['samples'] != expected_samples
            or invalid
            or not all(row['text'].strip() and row['output_tokens'] > 0 for row in rows)):
        raise RuntimeError(f'Incomplete or invalid benchmark run in {name}')
    if settings['dtype'] != 'bfloat16' or settings['batch_size'] != batch_size or settings.get('ascend_packed', False) != is_quant:
        raise RuntimeError(f'Unexpected dtype/batch/packed configuration in {name}: {settings}')
    if is_quant and report.get('decode_graph_replays', 0) <= 0:
        raise RuntimeError('Quantized run did not replay NPUGraph')
    samples[name] = [(row['id'], row['input_tokens']) for row in rows]
    comparison[name] = {
        'overall': report['overall'],
        'tasks': report['tasks'],
        'decode_graph_replays': report.get('decode_graph_replays', 0),
        'activation_dtype': settings['dtype'],
        'batch_size': settings['batch_size'],
        'data_sha256': metrics['selected_data_sha256'],
        'invalid_predictions': len(invalid),
        'scores': {
            'detection': metrics['primary_metrics']['detection']['overall'],
            'classification': metrics['primary_metrics']['classification']['overall'],
            'understanding': metrics['primary_metrics']['understanding']['overall'],
        },
    }

fp = comparison['fp-bf16']
quant = comparison['quant-int4-int8-a16']
if samples['fp-bf16'] != samples['quant-int4-int8-a16'] or fp['data_sha256'] != quant['data_sha256']:
    raise RuntimeError('Data5 inputs differed between FP and quantized runs')

comparison['sample_throughput_ratio'] = quant['overall']['samples_per_second'] / fp['overall']['samples_per_second']
comparison['output_token_throughput_ratio'] = (
    quant['overall']['output_tokens_per_second'] / fp['overall']['output_tokens_per_second']
)
comparison['per_task_speedup'] = {
    task: fp['tasks'][task]['seconds'] / quant['tasks'][task]['seconds']
    for task in ('detection', 'classification', 'understanding')
}
comparison['target_speedup'] = 1.30
comparison['meets_target'] = min(
    comparison['sample_throughput_ratio'],
    comparison['output_token_throughput_ratio'],
) > comparison['target_speedup']

text = json.dumps(comparison, indent=2) + '\n'
(root / 'comparison.json').write_text(text, encoding='utf-8')
print(text, end='')
raise SystemExit(0 if comparison['meets_target'] else 1)
PY

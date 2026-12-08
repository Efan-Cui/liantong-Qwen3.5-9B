#!/usr/bin/env bash
set -eo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
limit=${1:-6}
output=${2:-"$project/outputs/ascend-quant-benchmark-$(date +%Y%m%d-%H%M%S)"}
if [[ ! $limit =~ ^[1-9][0-9]*$ ]]; then
    echo 'The first argument must be a positive sample count per task.' >&2
    exit 2
fi
mkdir -p -- "$(dirname -- "$output")"
mkdir -- "$output"

unset PYTHONPATH RANK WORLD_SIZE LOCAL_RANK
source /usr/local/Ascend/cann/set_env.sh
source "$project/.venv-ascend-fp/bin/activate"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4

common=(
    --data-root /data/quant/data/data_new_5 --task all --split test
    --prompt-version categories --limit "$limit" --batch-size 1
    --device npu:0 --dtype bfloat16 --attention sdpa --no-enable-thinking
    --detection-max-new-tokens 512 --benchmark --execute
)
fp=(--model /data/quant/fp_model/Qwen3.5-9B --adapter /data/quant/fp_model/checkpoint-18396)
quant=(--model /data/quant/model/base --adapter /data/quant/model/adapter)

run() {
    local name=$1
    shift
    python -B -u "$project/test/test_lora.py" "${common[@]}" "$@" --output-dir "$output/$name" \
        2>&1 | tee "$output/$name.log"
}

run bf16 "${fp[@]}"
run bf16-fused "${fp[@]}" --ascend-gdn
run int4-int8 "${quant[@]}" --ascend-packed --ascend-gdn

python -B - "$output" <<'PY'
import json
from pathlib import Path
import sys

output = Path(sys.argv[1])
names = ('bf16', 'bf16-fused', 'int4-int8')
runs = {}
inputs = {}
for name in names:
    folder = output / name
    benchmark = json.loads((folder / 'benchmark.json').read_text())
    metrics = json.loads((folder / 'metrics.json').read_text())
    predictions = (folder / 'predictions.jsonl').read_text().splitlines()
    rows = [json.loads(line) for line in predictions]
    if not all(row['output_tokens'] > 0 and row['text'].strip() for row in rows):
        raise RuntimeError(f'Empty generation in {name}')
    if benchmark['overall']['samples'] != len(rows) or metrics['prediction_records'] != len(rows):
        raise RuntimeError(f'Incomplete benchmark in {name}')
    inputs[name] = [(row['id'], row['input_tokens']) for row in rows]
    runs[name] = {
        **benchmark['overall'],
        'data_sha256': metrics['selected_data_sha256'],
        'invalid_predictions': len(json.loads((folder / 'invalid_predictions.json').read_text())),
        'scores': {task: value['overall'] for task, value in metrics['primary_metrics'].items()
                   if task in ('detection', 'classification', 'understanding')},
    }
if len({run['data_sha256'] for run in runs.values()}) != 1 or any(
        records != inputs['bf16-fused'] for records in inputs.values()):
    raise RuntimeError('Benchmark inputs differ')

quant = runs['int4-int8']
comparison = {
    'runs': runs,
    'speedup_vs_bf16': quant['samples_per_second'] / runs['bf16']['samples_per_second'],
    'speedup_vs_bf16_fused': quant['samples_per_second'] / runs['bf16-fused']['samples_per_second'],
    'output_token_speedup_vs_bf16_fused': (
        quant['output_tokens_per_second'] / runs['bf16-fused']['output_tokens_per_second']),
    'target_speedup': 1.30,
}
comparison['meets_target'] = min(comparison['speedup_vs_bf16_fused'],
                                 comparison['output_token_speedup_vs_bf16_fused']) > comparison['target_speedup']
text = json.dumps(comparison, indent=2) + '\n'
(output / 'comparison.json').write_text(text)
print(text, end='')
if not comparison['meets_target']:
    raise SystemExit(1)
PY

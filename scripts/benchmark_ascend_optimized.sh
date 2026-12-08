#!/usr/bin/env bash
set -eo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
output=${1:-"$project/outputs/ascend-optimized-$(date +%Y%m%d-%H%M%S)"}
mkdir -- "$output"
unset PYTHONPATH RANK WORLD_SIZE LOCAL_RANK
source /usr/local/Ascend/cann/set_env.sh
source "$project/.venv-ascend-fp/bin/activate"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4

common=(
    --data-root /data/quant/data/data_new_5 --task detection --split test
    --prompt-version categories --limit 10 --batch-size 10
    --device npu:0 --dtype bfloat16 --attention sdpa --no-enable-thinking
    --detection-max-new-tokens 512 --ascend-gdn --ascend-causal-conv
    --ascend-decode-graph --benchmark --execute
)
run() {
    local name=$1
    shift
    python -B -u "$project/test/test_lora.py" "${common[@]}" "$@" --output-dir "$output/$name" \
        2>&1 | tee "$output/$name.log"
}

run bf16 --model /data/quant/fp_model/Qwen3.5-9B --adapter /data/quant/fp_model/checkpoint-18396 \
    --merge-lora --ascend-dense-mlp
run int4-int8-a16 --model /data/quant/model/base --adapter /data/quant/model/adapter --ascend-packed

python -B - "$output" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
comparison = {}
samples = {}
for name in ('bf16', 'int4-int8-a16'):
    directory = root / name
    report = json.loads((directory / 'benchmark.json').read_text())
    settings = json.loads((directory / 'run.json').read_text())['generation']
    metrics = json.loads((directory / 'metrics.json').read_text())
    invalid = json.loads((directory / 'invalid_predictions.json').read_text())
    rows = [json.loads(line) for line in (directory / 'predictions.jsonl').read_text().splitlines()]
    if (len(rows) != 10 or len({row['id'] for row in rows}) != 10 or metrics['prediction_records'] != 10
            or report['overall']['samples'] != 10 or report['decode_graph_replays'] <= 0 or invalid
            or not all(row['text'].strip() and row['output_tokens'] > 0 for row in rows)):
        raise RuntimeError(f'Incomplete Data5 benchmark in {name}')
    samples[name] = [(row['id'], row['input_tokens']) for row in rows]
    if settings['dtype'] != 'bfloat16' or settings['batch_size'] != 10 or settings['ascend_packed'] != (name != 'bf16'):
        raise RuntimeError(f'Unexpected dtype or batch configuration in {name}')
    comparison[name] = {**report['overall'], 'decode_graph_replays': report['decode_graph_replays'],
                        'activation_dtype': settings['dtype'], 'batch_size': settings['batch_size'],
                        'data_sha256': metrics['selected_data_sha256'], 'invalid_predictions': len(invalid),
                        'detection_scores': metrics['primary_metrics']['detection']['overall']}
fp, quant = comparison['bf16'], comparison['int4-int8-a16']
if samples['bf16'] != samples['int4-int8-a16'] or fp['data_sha256'] != quant['data_sha256']:
    raise RuntimeError('Data5 inputs differed between FP and quantized runs')
comparison['sample_throughput_ratio'] = quant['samples_per_second'] / fp['samples_per_second']
comparison['output_token_throughput_ratio'] = quant['output_tokens_per_second'] / fp['output_tokens_per_second']
comparison['meets_target'] = min(comparison['sample_throughput_ratio'], comparison['output_token_throughput_ratio']) > 1.30
text = json.dumps(comparison, indent=2) + '\n'
(root / 'comparison.json').write_text(text)
print(text, end='')
raise SystemExit(0 if comparison['meets_target'] else 1)
PY

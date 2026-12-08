#!/usr/bin/env bash
set -eo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mode=${1:-}
limit=${2:-0}

usage() {
    echo 'Usage: bash scripts/evaluate_ascend.sh MODE [LIMIT_PER_TASK=0] [OUTPUT_DIR]'
    echo 'Modes: fp-unoptimized, fp-opt, quant-opt, compare (baseline and quantized), all (three runs)'
    echo 'Use LIMIT_PER_TASK=0 for the full Data5 test split.'
}

if [[ $mode == --help || $mode == -h ]]; then
    usage
    exit 0
fi
if [[ $# -gt 3 || ! $limit =~ ^(0|[1-9][0-9]*)$ ]]; then
    usage >&2
    exit 2
fi
case "$mode" in
    fp-unoptimized|fp-opt|quant-opt) runs=("$mode") ;;
    compare) runs=(fp-unoptimized quant-opt) ;;
    all) runs=(fp-unoptimized fp-opt quant-opt) ;;
    *) usage >&2; exit 2 ;;
esac

output=${3:-"$project/outputs/ascend-data5-$mode-$(date -u +%Y%m%d-%H%M%S%N)"}
mkdir -p -- "$output"
output=$(cd -- "$output" && pwd)
if ! mkdir -- "$output/.evaluation-lock"; then
    printf 'Output directory is locked: %s\n' "$output" >&2
    exit 1
fi
trap 'rmdir -- "$output/.evaluation-lock"' EXIT
for name in "${runs[@]}"; do
    if [[ -e $output/$name || -e $output/$name.log ]]; then
        printf 'Previous run exists: %s/%s. Select a new output directory.\n' "$output" "$name" >&2
        exit 1
    fi
done
cd "$project"
source "$project/scripts/activate_ascend_cann9.sh"

detection_tokens=512
if [[ $limit == 0 ]]; then
    detection_tokens=4096
fi
common=(
    --allow-base-model-path-change --data-root "${DATA5_ROOT:-/data/quant/data/data_new_5}"
    --task all --split test --prompt-version categories --limit "$limit"
    --batch-size "${ASCEND_BATCH_SIZE:-48}" --understanding-batch-size "${ASCEND_UNDERSTANDING_BATCH_SIZE:-16}"
    --device "${ASCEND_EVAL_DEVICE:-npu:0}" --dtype bfloat16 --attention sdpa --no-enable-thinking
    --detection-max-new-tokens "$detection_tokens" --benchmark --execute
)
fp=(--model "${FP_BASE_MODEL:-/data/quant/fp_model/Qwen3.5-9B}"
    --adapter "${FP_LORA:-/data/quant/fp_model/checkpoint-18396}")
quant=(--model "${QUANT_BASE_MODEL:-/data/quant/model/base}"
       --adapter "${QUANT_LORA:-/data/quant/model/adapter}")
optimized=(--ascend-gdn --ascend-causal-conv --ascend-decode-graph)
report=("$project/scripts/report_ascend_comparison.py")

run() {
    local name=$1
    shift
    local start=$SECONDS
    printf 'START %s %s\n' "$(date -u +%FT%TZ)" "$name"
    python -B -u "$project/test/test_lora.py" "${common[@]}" "$@" --output-dir "$output/$name" \
        2>&1 | tee "$output/$name.log"
    local wall_seconds=$((SECONDS - start))
    printf 'END %s %s WALL_SECONDS=%s\n' "$(date -u +%FT%TZ)" "$name" "$wall_seconds"
    python -B "${report[@]}" --record-weights "$output/$name"
    printf '%s\n' "$wall_seconds" > "$output/$name/wall_seconds.txt"
}

{
    printf 'OUTPUT_DIR=%s\n' "$output"
    for name in "${runs[@]}"; do
        case "$name" in
            fp-unoptimized) run "$name" "${fp[@]}" ;;
            fp-opt) run "$name" "${fp[@]}" "${optimized[@]}" --merge-lora --ascend-dense-mlp ;;
            quant-opt) run "$name" "${optimized[@]}" --ascend-packed "${quant[@]}" ;;
        esac
    done
    if [[ $mode == compare || $mode == all ]]; then
        options=()
        if [[ $mode == all ]]; then options+=(--require-optimized-fp); fi
        if [[ $limit == 0 ]]; then options+=(--require-full); fi
        python -B "${report[@]}" "$output" "${options[@]}"
    fi
    printf 'DONE %s\n' "$output"
} 2>&1 | tee -a "$output/runner.log"

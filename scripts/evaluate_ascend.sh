#!/usr/bin/env bash
set -eo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mode=${1:-}
limit=${2:-0}

usage() {
    echo 'Usage: bash scripts/evaluate_ascend.sh MODE [LIMIT_PER_TASK=0] [OUTPUT_DIR]'
    echo 'Modes:'
    echo '  fp-unoptimized  Unoptimized BF16 + LoRA'
    echo '  fp-opt          Optimized BF16 + merged LoRA'
    echo '  quant-opt       Optimized AWQ + GPTQ INT4/INT8 + LoRA'
    echo '  compare         fp-unoptimized vs quant-opt (shared batch size)'
    echo '  compare-opt     fp-opt vs quant-opt (64G fastest defaults: bs=64, qa=24)'
    echo '  compare-32g     fp-unoptimized (bs=16, qa=4) vs quant-opt (bs=48, qa=16) for 32G HBM'
    echo '  all             fp-unoptimized, fp-opt, and quant-opt (shared batch size)'
    echo 'Use LIMIT_PER_TASK=0 for the full Data5 test split (e.g. 1000 for 3,000 samples across 3 tasks).'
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
    compare|compare-32g) runs=(fp-unoptimized quant-opt) ;;
    compare-opt) runs=(fp-opt quant-opt) ;;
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

if [[ -n ${ASCEND_DETECTION_MAX_NEW_TOKENS:-} ]]; then
    detection_tokens=$ASCEND_DETECTION_MAX_NEW_TOKENS
elif [[ $limit == 0 ]]; then
    detection_tokens=4096
else
    detection_tokens=512
fi

common=(
    --allow-base-model-path-change --data-root "${DATA5_ROOT:-/data/quant/data/data_new_5}"
    --task all --split test --prompt-version categories --limit "$limit"
    --device "${ASCEND_EVAL_DEVICE:-npu:0}" --dtype bfloat16 --attention sdpa --no-enable-thinking
    --detection-max-new-tokens "$detection_tokens" --benchmark --execute
)
fp=(--model "${FP_BASE_MODEL:-/data/quant/fp_model/Qwen3.5-9B}"
    --adapter "${FP_LORA:-/data/quant/fp_model/checkpoint-18396}")
quant=(--model "${QUANT_BASE_MODEL:-/data/quant/model/base}"
       --adapter "${QUANT_LORA:-/data/quant/model/adapter}")
optimized=(--ascend-gdn --ascend-causal-conv --ascend-decode-graph)
report=("$project/scripts/report_ascend_comparison.py")

batch_args_for() {
    local name=$1
    local bs qa_bs
    case "$mode:$name" in
        compare-32g:fp-unoptimized)
            bs=${ASCEND_FP_BATCH_SIZE:-16}
            qa_bs=${ASCEND_FP_UNDERSTANDING_BATCH_SIZE:-4}
            ;;
        compare-32g:quant-opt)
            bs=${ASCEND_QUANT_BATCH_SIZE:-48}
            qa_bs=${ASCEND_QUANT_UNDERSTANDING_BATCH_SIZE:-16}
            ;;
        compare-opt:fp-opt)
            bs=${ASCEND_FP_OPT_BATCH_SIZE:-${ASCEND_BATCH_SIZE:-64}}
            qa_bs=${ASCEND_FP_OPT_UNDERSTANDING_BATCH_SIZE:-${ASCEND_UNDERSTANDING_BATCH_SIZE:-24}}
            ;;
        compare-opt:quant-opt)
            bs=${ASCEND_QUANT_BATCH_SIZE:-${ASCEND_BATCH_SIZE:-64}}
            qa_bs=${ASCEND_QUANT_UNDERSTANDING_BATCH_SIZE:-${ASCEND_UNDERSTANDING_BATCH_SIZE:-24}}
            ;;
        *)
            bs=${ASCEND_BATCH_SIZE:-48}
            qa_bs=${ASCEND_UNDERSTANDING_BATCH_SIZE:-16}
            ;;
    esac
    printf '%s\n%s\n' "$bs" "$qa_bs"
}

run() {
    local name=$1
    shift
    local bs qa_bs
    { read -r bs; read -r qa_bs; } < <(batch_args_for "$name")
    local start=$SECONDS
    printf 'START %s %s BATCH_SIZE=%s UNDERSTANDING_BATCH_SIZE=%s\n' "$(date -u +%FT%TZ)" "$name" "$bs" "$qa_bs"
    python -B -u "$project/evaluation/evaluate_lora.py" "${common[@]}" \
        --batch-size "$bs" --understanding-batch-size "$qa_bs" "$@" --output-dir "$output/$name" \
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
    if [[ $mode == compare || $mode == compare-opt || $mode == compare-32g || $mode == all ]]; then
        options=()
        if [[ $mode == all ]]; then options+=(--require-optimized-fp); fi
        if [[ $mode == compare-opt ]]; then
            options+=(--baseline fp-opt)
            if [[ -n ${ASCEND_FP_OPT_BATCH_SIZE:-} || -n ${ASCEND_QUANT_BATCH_SIZE:-} || -n ${ASCEND_FP_OPT_UNDERSTANDING_BATCH_SIZE:-} || -n ${ASCEND_QUANT_UNDERSTANDING_BATCH_SIZE:-} ]]; then
                options+=(--allow-different-batch-size)
            fi
        fi
        if [[ $mode == compare-32g ]]; then options+=(--allow-different-batch-size); fi
        if [[ $limit == 0 ]]; then options+=(--require-full); fi
        python -B "${report[@]}" "$output" "${options[@]}"
    fi
    printf 'DONE %s\n' "$output"
} 2>&1 | tee -a "$output/runner.log"

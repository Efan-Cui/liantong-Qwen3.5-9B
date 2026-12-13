#!/usr/bin/env bash
[ -n "$BASH_VERSION" ] || exec bash "$0" "$@"
set -eo pipefail
# 910B 推理优化、评测和 API 服务共用环境
venv=${CANN9_VENV:-qwen-infer}
source "$(dirname "${BASH_SOURCE[0]}")/install_common.bash"
export CANN9_VENV="$venv"
[[ $(uname -m) == aarch64 ]] || fail "此脚本使用 Linux aarch64 安装包"
command -v npu-smi >/dev/null && npu-smi info || fail "请检查昇腾驱动和 NPU 映射"
root=${CANN9_ROOT:-/data/Ascend/cann921}
packages=${CANN9_INSTALLERS:-/data/cann921_installers}
toolkit=${CANN9_TOOLKIT_ENV:-$root/cann-9.2.1/set_env.sh}
atb=${CANN9_ATB_ENV:-$root/nnal/atb/set_env.sh}
ops="$(dirname "$toolkit")/opp/built-in/op_impl/ai_core/tbe/kernel/ascend910b"
missing=()
[[ -r "$toolkit" ]] || missing+=(toolkit)
[[ -d "$ops" ]] || missing+=(910b-ops)
[[ -r "$atb" ]] || missing+=(nnal)
installer() { echo "$packages/Ascend-cann-${1}_9.2.1_linux-aarch64.run"; }
for component in "${missing[@]}"; do
    (( ! check_only )) || fail "缺少 CANN 9.2.1 组件 $component，请核对 CANN9_ROOT"
    [[ -r $(installer "$component") ]] || fail "缺少安装包 $(installer "$component")"
done

prepare_env
if (( ! check_only )); then
    if (( ${#missing[@]} )); then
        mkdir -p "$root"
        # 在子 shell 加载 Toolkit，避免 CANN 的 PYTHONPATH 影响 pip。
        (
            export PATH="$venv/bin:$PATH"
            for component in "${missing[@]}"; do
                mode=--install
                if [[ $component == toolkit ]]; then
                    mode=--full
                else
                    source "$toolkit"
                fi
                bash "$(installer "$component")" "$mode" --quiet --install-path="$root"
            done
        )
    fi
    "$py" -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements-ascend-cann9.txt -r requirements-serve.txt .
fi
[[ -d "$ops" ]] || fail "缺少 910B 算子目录 $ops"
"$py" -m pip check
"$py" -m pip install --dry-run --no-index -q -r requirements-ascend-cann9.txt -r requirements-serve.txt
source scripts/activate_ascend_cann9.sh
"$py" - <<'PY'
import torch, torch_npu, torchvision, triton, av, fastapi, uvicorn, python_multipart
from transformers import Qwen3_5ForConditionalGeneration
from quant_deploy import InferenceEngine
from quant_deploy.optimization import ascend_linear, kernels

if not torch.npu.is_available():
    raise SystemExit("NPU 不可用，请检查驱动挂载、CANN 和 ASCEND_RT_VISIBLE_DEVICES")
x = torch.ones((16, 16), device="npu:0", dtype=torch.bfloat16)
assert (x @ x)[0, 0].item() == 16
print(torch.npu.get_device_name(0), "torch", torch.__version__, "torch_npu", torch_npu.__version__)
PY
echo '昇腾推理环境验证通过。新终端执行 source scripts/activate_ascend_cann9.sh'

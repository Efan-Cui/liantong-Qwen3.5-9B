#!/usr/bin/env bash
[ -n "$BASH_VERSION" ] || exec bash "$0" "$@"
set -eo pipefail
# NVIDIA GPU 上的 AWQ + GPTQ 校准和压缩导出
venv=${QUANT_VENV:-quant}
source "$(dirname "${BASH_SOURCE[0]}")/install_common.bash"
command -v nvidia-smi >/dev/null && nvidia-smi -L || fail "请检查 NVIDIA 驱动和 GPU 映射"
prepare_env
cuda=${TORCH_CUDA:-cu128}
[[ $cuda =~ ^cu[0-9]+$ ]] || fail "TORCH_CUDA 示例为 cu128"
if (( ! check_only )); then
    "$py" -m pip install --extra-index-url "https://download.pytorch.org/whl/$cuda" \
        "torch==2.10.0+$cuda" "torchvision==0.25.0+$cuda"
    BUILD_TYPE=dev SETUPTOOLS_SCM_PRETEND_VERSION=0.15.1.dev66+g2de1fe83f \
        "$py" -m pip install ./llm-compressor . "torch==2.10.0+$cuda" \
        "torchvision==0.25.0+$cuda" "transformers==5.16.0" "peft==0.20.0" "pycocotools>=2.0.10,<3" \
        "compressed-tensors${COMPRESSED_TENSORS_SPEC:->=0.20.2a2,<0.21}"
fi
"$py" -m pip check
"$py" - <<'PY'
import torch, torchvision
from pycocotools.cocoeval import COCOeval
from importlib.metadata import version
from quant_deploy import Quantizer
from quant_deploy.quantization.pipeline import run_calibration

if not torch.cuda.is_available():
    raise SystemExit("CUDA 不可用，请检查驱动、PyTorch 和 CUDA_VISIBLE_DEVICES")
x = torch.ones((16, 16), device="cuda:0", dtype=torch.bfloat16)
assert (x @ x)[0, 0].item() == 16
print(torch.cuda.get_device_name(0), "CUDA", torch.version.cuda)
for package in ("torch", "torchvision", "transformers", "llmcompressor", "compressed-tensors"):
    print(package, version(package))
PY
printf '量化环境验证通过。新终端执行 source %q/bin/activate\n' "$venv"

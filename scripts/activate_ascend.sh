#!/usr/bin/env bash
# Source this file to activate the Ascend 910B2 (CANN 8.2.RC1) inference environment:
#   source scripts/activate_ascend.sh

unset PYTHONPATH RANK WORLD_SIZE LOCAL_RANK
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
source /data/quant/qwen_lora_layers_project_quant/.venv-ascend-fp/bin/activate
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4

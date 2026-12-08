#!/usr/bin/env bash
# Activate CANN 9.2.1 + PyTorch 2.10.0 + torch-npu 2.10.0.post7 + Triton-Ascend
unset PYTHONPATH RANK WORLD_SIZE LOCAL_RANK ASCEND_TOOLKIT_HOME ASCEND_OPP_PATH ASCEND_AICPU_PATH ASCEND_HOME_PATH TOOLCHAIN_HOME
cann9_project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cann9_root=${CANN9_ROOT:-/data/Ascend/cann921}
cann9_driver=${ASCEND_DRIVER_ROOT:-/usr/local/Ascend/driver}
cann9_venv=${CANN9_VENV:-"$cann9_project/.venv-ascend-cann9"}
cann9_toolkit_env=${CANN9_TOOLKIT_ENV:-"$cann9_root/cann-9.2.1/set_env.sh"}
cann9_atb_env=${CANN9_ATB_ENV:-"$cann9_root/nnal/atb/set_env.sh"}
for cann9_env in "$cann9_toolkit_env" "$cann9_atb_env" "$cann9_venv/bin/activate"; do
    if [[ ! -r $cann9_env ]]; then
        printf 'Missing Ascend environment file: %s\n' "$cann9_env" >&2
        return 1
    fi
done
export LD_LIBRARY_PATH="$cann9_driver/lib64/driver:$cann9_driver/lib64/common"
source "$cann9_toolkit_env" || return
source "$cann9_atb_env" || return
source "$cann9_venv/bin/activate" || return
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
unset cann9_project cann9_root cann9_driver cann9_venv cann9_toolkit_env cann9_atb_env cann9_env

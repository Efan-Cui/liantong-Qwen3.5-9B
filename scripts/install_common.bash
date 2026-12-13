# 两个安装入口共用。由入口传入 venv 和命令行参数。
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
unset PYTHONPATH PYTHONHOME
fail() { echo "错误：$*" >&2; exit 1; }
case "$*" in
    "") check_only=0 ;;
    --check) check_only=1 ;;
    -h|--help) echo "用法：bash $0 [--check]  （默认安装并验证，--check 仅验证）"; exit 0 ;;
    *) fail "用法：bash $0 [--check]" ;;
esac
venv=$(realpath -m "$venv")
py="$venv/bin/python"
[[ ! -e "$venv" || -f "$venv/pyvenv.cfg" ]] || fail "$venv 已存在且不是虚拟环境"
[[ $(uname -s) == Linux ]] || fail "请使用 Linux 服务器"

install_build_tools() {
    [[ ${SKIP_APT:-0} == 1 ]] && return 0
    command -v apt-get >/dev/null || fail "请先准备编译依赖并设置 SKIP_APT=1"
    local admin=()
    if (( EUID != 0 )); then
        command -v sudo >/dev/null || fail "缺少 sudo，请由管理员安装编译依赖后设置 SKIP_APT=1"
        admin=(sudo)
    fi
    "${admin[@]}" apt-get update
    "${admin[@]}" apt-get install -y build-essential cmake ninja-build curl ca-certificates \
        xz-utils libssl-dev zlib1g-dev libffi-dev libbz2-dev liblzma-dev \
        libreadline-dev libsqlite3-dev libncurses-dev libgdbm-dev uuid-dev libgomp1
}

build_python() (
    work=$(mktemp -d)
    trap 'rm -rf "$work"' EXIT
    cd "$work"
    curl -fSL --retry 3 https://www.python.org/ftp/python/3.11.13/Python-3.11.13.tar.xz -o python.tar.xz
    tar -xf python.tar.xz
    cd Python-3.11.13
    ./configure --prefix="$prefix" --with-ensurepip=install
    make -j"${BUILD_JOBS:-4}"
    make altinstall
)

prepare_env() {
    local prefix="$PWD/.venv-python311" python_bin=${PYTHON_BIN:-}
    if (( ! check_only )); then
        install_build_tools
        if [[ ! -x "$py" ]]; then
            if [[ -z "$python_bin" ]]; then
                python_bin=$(command -v python3.11 || true)
                if [[ -z "$python_bin" && -x /usr/local/python3.11.13/bin/python3.11 ]]; then
                    python_bin=/usr/local/python3.11.13/bin/python3.11
                fi
                if [[ -z "$python_bin" ]] || ! "$python_bin" -c "import ensurepip, venv" 2>/dev/null; then
                    python_bin="$prefix/bin/python3.11"
                    [[ -x "$python_bin" ]] || build_python
                fi
            fi
            "$python_bin" -c 'import sys; assert sys.version_info[:2] == (3,11)' || fail "PYTHON_BIN 需要 Python 3.11"
            "$python_bin" -m venv "$venv" || fail "请确认 Python 3.11 包含 venv 和 ensurepip"
        fi
    fi
    [[ -x "$py" ]] || fail "未找到 $py，请先运行安装命令"
    "$py" -c 'import sys; assert sys.prefix != sys.base_prefix and sys.version_info[:2] == (3,11); print(sys.executable, sys.version)' || fail "需要独立的 Python 3.11 虚拟环境"
    if (( ! check_only )); then
        "$py" -m pip install --upgrade pip setuptools wheel
    fi
}

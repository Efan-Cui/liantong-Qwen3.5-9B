#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python=${PYTHON:-python}

exec "$python" -Bu "$root/tools/run_requantization_suite.py" "$@"

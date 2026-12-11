#!/usr/bin/env bash
set -eo pipefail

project_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_dir"

source scripts/activate_ascend_cann9.sh
exec python -u serve/serve_ascend.py "$@"

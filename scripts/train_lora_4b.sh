#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
"${PYTHON:-python}" "$PROJECT_ROOT/tools/launch_training.py" --model Qwen/Qwen3.5-4B "$@"

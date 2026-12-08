#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
"${PYTHON:-python}" "$PROJECT_ROOT/test/test_lora.py" --model Qwen/Qwen3.5-4B "$@"

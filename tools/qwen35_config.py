"""Shared model and checkpoint validation for legacy scripts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant_deploy.model_config import (
    DEFAULT_MODEL, MODEL_TYPE, latest_checkpoint, output_name, resolve_adapter,
    validate_checkpoint, validate_model_config, validate_model_reference,
)

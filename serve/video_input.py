"""Compatibility imports for existing callers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant_deploy.inference.video import load_video

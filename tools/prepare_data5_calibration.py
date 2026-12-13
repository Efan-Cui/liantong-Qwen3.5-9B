"""Prepare the Data5 training calibration set."""
import argparse
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from quant_deploy.quantization.prepare import (
    CALIBRATION_SIZE, image_key, image_path, key, plan, prepare, validate,
)

DATA = Path(os.getenv('QUANT_DATA_ROOT', '/data/quant'))
DATA_ROOT = Path(os.getenv('DATA5_ROOT', DATA / 'data/data_new_5'))
DEFAULT_CALIBRATION = PROJECT / 'outputs/data5_calibration'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument('--check-only', action='store_true', help='Print quotas and raw candidate counts; write nothing')
    args = parser.parse_args()
    try:
        prepare(args.data_root, args.output_dir, args.check_only)
    except ValueError as exc:
        parser.exit(1, f'{exc}\n')

"""Export an integer-quantized Qwen3.5-9B base and its independent FP16 LoRA."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant_deploy import Quantizer
from quant_deploy.compression.layout import QA_LAYOUT

DATA = Path(os.getenv('QUANT_DATA_ROOT', '/data/quant'))


def quantize(args):
    quantizer = Quantizer(args.model, args.adapter, args.profile, args.weight_layout)
    report = quantizer.quantize(
        args.calibration_dir, args.output_dir or DATA / 'output/quant_model_awq_gptq_qa_g64',
        limit=args.limit, grid_points=args.grid_points,
        allow_test_calibration=args.allow_test_calibration,
    )
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=DATA / 'fp_model/Qwen3.5-9B')
    parser.add_argument('--adapter', type=Path, default=DATA / 'fp_model/checkpoint-18396')
    parser.add_argument('--calibration-dir', type=Path, default=DATA / 'data5_calibration')
    parser.add_argument('--profile', choices=('awq_gptq',), default='awq_gptq', help=argparse.SUPPRESS)
    parser.add_argument('--weight-layout', choices=(QA_LAYOUT,), default=QA_LAYOUT)
    parser.add_argument('--output-dir', type=Path, help='Override the output directory for the selected profile')
    parser.add_argument('--limit', type=int, default=512)
    parser.add_argument('--allow-test-calibration', action='store_true',
                        help='Opt in to the separate 640- or 768-example experiment with a verified QA holdout')
    parser.add_argument('--grid-points', type=int, default=10)
    quantize(parser.parse_args())

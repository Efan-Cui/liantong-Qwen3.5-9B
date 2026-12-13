"""Qwen3.5 AWQ + GPTQ entry point. CUDA dependencies load only on use."""
from pathlib import Path

from ..compression.layout import QA_LAYOUT
from ..model_config import resolve_adapter


class Quantizer:
    def __init__(self, model_path, adapter_path, method='awq_gptq', weight_layout=QA_LAYOUT):
        if method != 'awq_gptq' or weight_layout != QA_LAYOUT:
            raise ValueError('Supported recipe: awq_gptq with qa-g64')
        self.model = Path(model_path)
        self.adapter = Path(adapter_path)

    def quantize(self, calibration_dir, output_dir, *, limit=512, grid_points=10,
                 allow_test_calibration=False):
        """Calibrate and export base, adapter and report to an empty directory."""
        if grid_points < 3:
            raise ValueError('AWQ duo scaling requires at least three grid points')
        if not allow_test_calibration and limit != 512:
            raise ValueError('qa-g64 requires 512 train calibration rows unless test calibration is enabled')
        output = Path(output_dir).resolve()
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise FileExistsError(f'Output directory is not empty: {output}')

        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for this quantization calibration')
        from .pipeline import run_calibration

        return run_calibration(
            self.model.resolve(), resolve_adapter(self.adapter), Path(calibration_dir).resolve(),
            output, limit, grid_points, allow_test_calibration,
        )

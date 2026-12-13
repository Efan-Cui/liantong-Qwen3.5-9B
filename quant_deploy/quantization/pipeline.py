"""Run AWQ and GPTQ in separate passes before packing the weights."""
import torch
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.utils import load_context
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from .awq import RecordAWQScales, language_awq_mappings
from .calibration import calibration_loader
from .gptq import RecordGPTQ, split_gptq_groups, target_recipe
from ..compression.exporter import export_model


def run_calibration(source, adapter, calibration_dir, output, limit, grid_points, allow_test_calibration):
    output.parent.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(source, local_files_only=True)
    calibration, manifest = calibration_loader(
        calibration_dir, processor, limit,
        allow_test_calibration=allow_test_calibration)
    with load_context(Qwen3_5ForConditionalGeneration, load_mtp=True):
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            source, device_map='cpu', dtype=torch.bfloat16,
            local_files_only=True, attn_implementation='sdpa',
        )
    smoothing = RecordAWQScales(
        mappings=language_awq_mappings(model), offload_device=torch.device('cpu'),
        n_grid=grid_points,
    )
    groups = target_recipe(model)
    gptq_groups, fallback_groups = split_gptq_groups(groups)
    gptq = RecordGPTQ(
        config_groups=gptq_groups,
        actorder='weight',
        batched_quantization=None,
    )
    # The independent pipeline runs the weight-only RTN groups data-free.
    recipe = [smoothing, gptq, QuantizationModifier(config_groups=fallback_groups)]
    oneshot(
        model=model, processor=processor, dataset=calibration, recipe=recipe,
        # Collect GPTQ Hessians in their own pass after any AWQ scaling.
        pipeline='independent',
        sequential_offload_device='cpu',
        # Treat the unused draft as a leaf so FX only traces the image-to-text path.
        sequential_targets=[r're:^model\.language_model\.layers\.\d+$',
                            'Qwen3_5VisionBlock', 'mtp'],
        sequential_targets_per_subgraph=1,
        propagate_error=True,
    )
    awq_scales = smoothing._scales
    if len(awq_scales) != 96:
        raise ValueError(f'Expected 96 AWQ scale groups, got {len(awq_scales)}')
    missing = gptq.resolved_targets - gptq._processed_names
    if missing:
        raise ValueError(f'GPTQ did not collect calibration inputs for: {sorted(missing)}')
    calibration_info = {
        'calibration_samples': limit,
        'calibration_sha256': manifest['calibration_sha256'],
        'awq_grid_points': grid_points,
        'gptq_matrices': len(gptq._processed_names) - len(gptq._rtn_fallbacks),
        'gptq_rtn_fallbacks': sorted(gptq._rtn_fallbacks),
    }
    if allow_test_calibration:
        calibration_info['holdout_sha256'] = manifest['holdout_sha256']
    return export_model(model, processor, source, adapter, output, awq_scales, calibration_info)

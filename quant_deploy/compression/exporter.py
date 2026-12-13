"""Write packed weights and verify shapes, bit widths and file sizes."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import safe_open

from .layout import EXPECTED_COUNTS, QA_LAYOUT, weight_bits, weight_scheme
from .lora_compensation import save_adapter
from ..data import file_hash


def inspect_export(source, base, adapter):
    expected = {}
    files = sorted(source.glob('*.safetensors'))
    for path in files:
        with safe_open(path, framework='pt') as handle:
            for key in handle.keys():
                tensor = handle.get_slice(key)
                shape = tensor.get_shape()
                if key.endswith('.weight') and len(shape) == 2:
                    name = key.removesuffix('.weight')
                    bits = weight_bits(name)
                    if bits is not None:
                        expected[name] = (bits, shape)
                        continue
    exported = {}
    base_shards = sorted(base.glob('*.safetensors'))
    for path in base_shards:
        with safe_open(path, framework='pt') as handle:
            for key in handle.keys():
                tensor = handle.get_slice(key)
                exported[key] = (tensor.get_dtype(), tensor.get_shape())
    counts = Counter()
    for name, (original_bits, (rows, columns)) in expected.items():
        bits, group_size = weight_scheme(name, original_bits)
        packed = exported.get(f'{name}.weight_packed')
        dense = exported.get(f'{name}.weight')
        scale = exported.get(f'{name}.weight_scale')
        pack_factor = 32 // bits
        valid_weights = packed == ('I32', [rows, (columns + pack_factor - 1) // pack_factor])
        valid_weights |= bits == 8 and dense == ('I8', [rows, columns])
        scale_count = columns // group_size if group_size else 1
        valid_scale = scale is not None and scale[0] in ('F16', 'BF16') and scale[1] == [rows, scale_count]
        if not valid_weights or not valid_scale:
            raise ValueError(f'Unexpected INT{bits} storage for {name}: {packed}, {dense}, {scale}')
        counts[bits] += 1
    expected_counts = {4: EXPECTED_COUNTS[4] - 1, 8: EXPECTED_COUNTS[8] + 1}
    if counts != expected_counts:
        raise ValueError(f'Unexpected exported matrix counts: {dict(counts)}')
    with safe_open(adapter / 'adapter_model.safetensors', framework='pt') as handle:
        if len(handle.keys()) != 716 or any(handle.get_slice(key).get_dtype() != 'F16' for key in handle.keys()):
            raise ValueError('Expected 716 FP16 LoRA tensors')
    return dict(counts), sum(p.stat().st_size for p in base_shards) + (adapter / 'adapter_model.safetensors').stat().st_size


def export_model(model, processor, source, adapter, output, awq_scales, calibration):
    from compressed_tensors.offload import remove_dispatch

    original_bytes = sum(p.stat().st_size for p in source.glob('*.safetensors'))
    original_bytes += (adapter / 'adapter_model.safetensors').stat().st_size

    with TemporaryDirectory(dir=output.parent, prefix='.awq-export-') as tmp:
        stage = Path(tmp) / 'model'
        base_out, adapter_out = stage / 'base', stage / 'adapter'
        # Some modules outside the calibration graph can remain on CUDA.
        # Normalize their placement too, so packing and saving use only CPU.
        remove_dispatch(model)
        model.to('cpu')
        model.save_pretrained(base_out, save_compressed=True)
        processor.save_pretrained(base_out)
        save_adapter(adapter, adapter_out, awq_scales, output / 'base')
        counts, quantized_bytes = inspect_export(source, base_out, adapter_out)
        if quantized_bytes * 10 > original_bytes * 3:
            raise ValueError(f'Export exceeds the 30% size limit: {quantized_bytes} bytes')
        report = {
            'method': 'AWQ scaling then GPTQ for observed linear layers, weight min/max for embeddings, lm_head and MTP',
            'source': str(source), 'adapter_source': str(adapter),
            'adapter_source_sha256': {name: file_hash(adapter / name)
                                      for name in ('adapter_config.json', 'adapter_model.safetensors')},
            **calibration,
            'awq_scale_groups': len(awq_scales),
            'profile': 'awq_gptq',
            'weight_layout': QA_LAYOUT,
            'matrices_by_format': {f'int{bits}': count for bits, count in counts.items()},
            'matrices_by_bits': counts,
            'adapter_dtype': 'float16',
            'original_weight_bytes': original_bytes, 'quantized_weight_bytes': quantized_bytes,
            'reduction_percent': (1 - quantized_bytes / original_bytes) * 100,
        }
        (stage / 'quantization_report.json').write_text(json.dumps(report, indent=2) + '\n')
        stage.rename(output)
    return report

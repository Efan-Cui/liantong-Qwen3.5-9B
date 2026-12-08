"""Export an integer-quantized Qwen3.5-9B base and its independent FP16 LoRA."""

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from compressed_tensors.offload import remove_dispatch
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform.awq import AWQModifier
from llmcompressor.modifiers.transform.awq.dynamic_mappings import build_hybrid_attention_mappings
from llmcompressor.modifiers.transform.awq.mappings import AWQMapping
from llmcompressor.utils import load_context
from pydantic import PrivateAttr
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from evaluation_data import file_hash, read_jsonl
from evaluation_understanding import TASKS, user_messages
from qwen35_config import resolve_adapter


DATA = Path('/home/featurize/data')
LANGUAGE = 'model.language_model'
EXPECTED_COUNTS = {4: 226, 8: 142}
INT4_GROUP_SIZE = 128
MTP_LINEAR_COUNT = 8
QA_LAYOUT = 'qa-g64'
QA_OUTPUT_PROJECTION = f'{LANGUAGE}.layers.31.mlp.down_proj'


def weight_bits(module):
    if module.startswith(f'{LANGUAGE}.layers.'):
        return 8 if '.self_attn.' in module else 4
    if module.startswith('mtp.') or module in (f'{LANGUAGE}.embed_tokens', 'lm_head'):
        return 4
    if module.startswith(('model.visual.blocks.', 'model.visual.merger.')):
        return 8
    return None


def weight_scheme(name, original_bits):
    group_size = INT4_GROUP_SIZE if original_bits == 4 else None
    if original_bits == 4 and not name.startswith('mtp.'):
        if name == QA_OUTPUT_PROJECTION:
            return 8, None
        group_size = 32 if name == 'lm_head' else 64
    return original_bits, group_size


def target_recipe(model):
    counts = Counter()
    draft_count = 0
    targets = {}
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            bits = weight_bits(name)
            if bits is not None:
                counts[bits] += 1
                draft_count += name.startswith('mtp.')
                targets.setdefault(weight_scheme(name, bits), []).append(name)
    if counts != EXPECTED_COUNTS or draft_count != MTP_LINEAR_COUNT:
        raise ValueError(f'Qwen3.5-9B layer layout differs from the recipe: {counts}')
    groups = {}
    for (bits, group_size), names in targets.items():
        # The 4304-column vision projections use channel scales, so they do not
        # require their input width to divide by an INT4 group size.
        name = f'int{bits}'
        if group_size is not None:
            name += f'_g{group_size}'
        groups[name] = QuantizationScheme(
            targets=names,
            weights=QuantizationArgs(
                num_bits=bits, type='int', symmetric=True, dynamic=False,
                strategy='group' if group_size else 'channel',
                group_size=group_size,
                observer='memoryless_minmax',
            ),
        )
    return groups


def split_gptq_groups(groups):
    # GPTQ skips embeddings and detection never calls MTP. The vocabulary head
    # also uses RTN to avoid large GPTQ solver buffers for its 248,320 rows.
    gptq_groups, fallback_groups = {}, {}
    for name, scheme in groups.items():
        gptq_targets, fallback_targets = [], []
        for target in scheme.targets:
            fallback = (
                target.startswith('mtp.')
                or target in (f'{LANGUAGE}.embed_tokens', 'lm_head')
            )
            (fallback_targets if fallback else gptq_targets).append(target)
        if gptq_targets:
            gptq_groups[name] = scheme.model_copy(update={'targets': gptq_targets})
        if fallback_targets:
            fallback_groups[name] = scheme.model_copy(update={'targets': fallback_targets})
    return gptq_groups, fallback_groups


def language_awq_mappings(model):
    # Scope the upstream dynamic recipe to the main decoder. The draft head
    # has similarly named projections, but normal calibration does not call it.
    mappings = build_hybrid_attention_mappings(model)
    if not mappings:
        raise ValueError('Could not build Qwen3.5 hybrid attention mappings')
    prefix = r're:^model\.language_model\..*'
    return [
        AWQMapping(prefix + mapping.smooth_layer.removeprefix('re:.*'),
                   [prefix + name.removeprefix('re:.*') for name in mapping.balance_layers])
        for mapping in mappings
    ]


class RecordAWQScales(AWQModifier):
    _scales: list = PrivateAttr(default_factory=list)

    def _compute_best_scale(self, mapping, fp16_outputs, orig_layer_weights):
        scales = super()._compute_best_scale(mapping, fp16_outputs, orig_layer_weights)
        if mapping.is_gqa or not (torch.isfinite(scales).all() and (scales > 0).all()):
            raise ValueError(f'Unsupported AWQ scaling for {mapping.smooth_name}')
        self._scales.append((mapping.smooth_name, tuple(mapping.balance_names), scales.float()))
        return scales

    def on_calibration_end(self, state, event, **kwargs):
        super().on_calibration_end(state, event, **kwargs)
        # AWQ pins its activation cache for grid search. Release reusable host
        # allocations before the independent pipeline builds the GPTQ cache.
        gc.collect()
        torch.cuda.synchronize()
        empty_host_cache = getattr(torch._C, '_host_emptyCache', None)
        if empty_host_cache is not None:
            before = torch.cuda.memory.host_memory_stats()['allocated_bytes.current']
            empty_host_cache()
            after = torch.cuda.memory.host_memory_stats()['allocated_bytes.current']
            print(f'AWQ released {(before - after) / 2**30:.2f} GiB of cached pinned host memory', flush=True)


class RecordGPTQ(GPTQModifier):
    _processed_names: set[str] = PrivateAttr(default_factory=set)
    _rtn_fallbacks: tuple[str, ...] = PrivateAttr(default=())

    def compress_module_list(self, module_list):
        super().compress_module_list(module_list)
        self._processed_names.update(self._module_names[module] for module in module_list)
        # The upstream modifier clears this list when the recipe finalizes.
        self._rtn_fallbacks = tuple(self._rtn_fallback_module_names)


def save_adapter(source, destination, scales, base_destination):
    weights = load_file(source / 'adapter_model.safetensors')
    for smooth, balances, scale in scales:
        for name in balances:
            key = f'base_model.model.{name}.lora_A.weight'
            weights[key] = weights[key].float() * scale.view(1, -1)
        if smooth.endswith('.mlp.up_proj'):
            key = f'base_model.model.{smooth}.lora_B.weight'
            weights[key] = weights[key].float() / scale.view(-1, 1)
    destination.mkdir()
    config = json.loads((source / 'adapter_config.json').read_text())
    config['base_model_name_or_path'] = str(base_destination)
    (destination / 'adapter_config.json').write_text(json.dumps(config, indent=2) + '\n')
    cast = {name: weight.to(torch.float16) for name, weight in weights.items()}
    if not all(torch.isfinite(weight).all() for weight in cast.values()):
        raise ValueError('LoRA has non-finite FP16 weights')
    save_file(cast, destination / 'adapter_model.safetensors', metadata={'format': 'pt'})


def calibration_loader(directory, processor, limit, *, allow_test_calibration=False):
    manifest = json.loads((directory / 'manifest.json').read_text())
    path = directory / 'calibration.jsonl'
    expected_split = 'train+understanding-test-calibration' if allow_test_calibration else 'train'
    if manifest['split'] != expected_split or file_hash(path) != manifest['calibration_sha256']:
        raise ValueError('Calibration JSONL or split differs from the expected sample manifest')
    rows = list(read_jsonl(path))
    expected_sizes = (640, 768) if allow_test_calibration else (512,)
    if len(rows) not in expected_sizes or not 1 <= limit <= len(rows):
        raise ValueError(f'Expected a calibration size in {expected_sizes} and a valid limit')
    tasks = Counter(row.get('task', 'detection') for row in rows)
    if not tasks.keys() <= set(TASKS) or tasks != manifest.get('tasks', {'detection': len(rows)}):
        raise ValueError(f'Calibration task counts differ from the manifest: {tasks}')
    if allow_test_calibration and (tasks != {'detection': 256, 'classification': 256,
                                           'understanding': len(rows) - 512}
                                   or not manifest.get('holdout_sha256')):
        raise ValueError('Test-derived calibration requires 512 original rows, 128 or 256 QA rows, and a holdout')
    processor.image_processor.size['shortest_edge'] = 16384
    processor.image_processor.size['longest_edge'] = 458752

    def collate(batch):
        row, = batch
        prompt, answer = row['conversations']
        images = row['image'] if isinstance(row['image'], list) else [row['image']]
        sample = {'task': row.get('task', 'detection'), 'image': images[0],
                  'images': images, 'prompt': prompt['value']}
        messages = user_messages(sample, directory, directory)
        messages.append({'role': 'assistant', 'content': answer['value']})
        return dict(processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False,
            enable_thinking=False, return_dict=True, return_tensors='pt',
        ))

    return DataLoader(rows[:limit], batch_size=1, collate_fn=collate), manifest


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


def quantize(args):
    if args.grid_points < 3:
        raise ValueError('AWQ duo scaling requires at least three grid points')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this quantization calibration')
    source = args.model.resolve()
    adapter = resolve_adapter(args.adapter)
    if not args.allow_test_calibration and args.limit != 512:
        raise ValueError('qa-g64 requires 512 train calibration rows unless test calibration is explicitly enabled')
    default_dir = 'quant_model_awq_gptq_qa_g64'
    output = (args.output_dir or DATA / 'output' / default_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    original_bytes = sum(p.stat().st_size for p in source.glob('*.safetensors'))
    original_bytes += (adapter / 'adapter_model.safetensors').stat().st_size

    processor = AutoProcessor.from_pretrained(source, local_files_only=True)
    calibration, manifest = calibration_loader(
        args.calibration_dir.resolve(), processor, args.limit,
        allow_test_calibration=args.allow_test_calibration)
    with load_context(Qwen3_5ForConditionalGeneration, load_mtp=True):
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            source, device_map='cpu', dtype=torch.bfloat16,
            local_files_only=True, attn_implementation='sdpa',
        )
    smoothing = RecordAWQScales(
        mappings=language_awq_mappings(model), offload_device=torch.device('cpu'),
        n_grid=args.grid_points,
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
        pipeline='independent' if gptq is not None else 'sequential',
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
    if gptq is not None:
        missing = gptq.resolved_targets - gptq._processed_names
        if missing:
            raise ValueError(f'GPTQ did not collect calibration inputs for: {sorted(missing)}')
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
            'calibration_samples': args.limit,
            'calibration_sha256': manifest['calibration_sha256'],
            'awq_grid_points': args.grid_points,
            'awq_scale_groups': len(awq_scales),
            'profile': 'awq_gptq',
            'weight_layout': QA_LAYOUT,
            'matrices_by_format': {f'int{bits}': count for bits, count in counts.items()},
            'matrices_by_bits': counts,
            'adapter_dtype': 'float16',
            'original_weight_bytes': original_bytes, 'quantized_weight_bytes': quantized_bytes,
            'reduction_percent': (1 - quantized_bytes / original_bytes) * 100,
        }
        report['gptq_matrices'] = len(gptq._processed_names) - len(gptq._rtn_fallbacks)
        report['gptq_rtn_fallbacks'] = sorted(gptq._rtn_fallbacks)
        if args.allow_test_calibration:
            report['holdout_sha256'] = manifest['holdout_sha256']
        (stage / 'quantization_report.json').write_text(json.dumps(report, indent=2) + '\n')
        stage.rename(output)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=DATA / 'fp_model/Qwen3.5-9B')
    parser.add_argument('--adapter', type=Path, default=DATA / 'fp_model/last-checkpoint')
    parser.add_argument('--calibration-dir', type=Path, default=DATA / 'cla_data')
    parser.add_argument('--profile', choices=('awq_gptq',), default='awq_gptq', help=argparse.SUPPRESS)
    parser.add_argument('--weight-layout', choices=(QA_LAYOUT,), default=QA_LAYOUT)
    parser.add_argument('--output-dir', type=Path, help='Override the output directory for the selected profile')
    parser.add_argument('--limit', type=int, default=512)
    parser.add_argument('--allow-test-calibration', action='store_true',
                        help='Opt in to the separate 640- or 768-example experiment with a verified QA holdout')
    parser.add_argument('--grid-points', type=int, default=10)
    quantize(parser.parse_args())

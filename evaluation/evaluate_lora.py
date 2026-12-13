"""Generate test/validation answers with dense Qwen3.5 + optional LoRA; preview by default."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone, timedelta
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from evaluation_data import PROJECT, file_hash, fingerprint, read_jsonl
from evaluation_understanding import load_samples, user_messages
from evaluation_report import evaluate, save_report, export_understanding
from qwen35_config import DEFAULT_MODEL, output_name, resolve_adapter, validate_model_reference, validate_model_config


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, default=PROJECT)
    p.add_argument('--data-root', type=Path, help='Directory containing task folders; default: project-root/data')
    p.add_argument('--model', default=os.environ.get('MODEL_PATH', DEFAULT_MODEL))
    p.add_argument('--allow-base-model-path-change', action='store_true',
                   help='Allow a relocated copy of the original base model; only bypasses the saved path comparison')
    adapters = p.add_mutually_exclusive_group()
    adapters.add_argument('--adapter', type=Path, help='Final LoRA directory or checkpoint-* directory')
    adapters.add_argument('--base-only', action='store_true', help='Explicitly evaluate the base model without LoRA')
    p.add_argument('--task', choices=('all', 'both', 'detection', 'classification', 'understanding'), default='both')
    p.add_argument('--domain', choices=('all', 'general', 'specialized'), default='all')
    p.add_argument('--understanding-max-new-tokens', type=int, help='Default: 128; thinking: 8192')
    p.add_argument('--understanding-batch-size', type=int, help='Separate multi-image QA batch size; defaults to --batch-size')
    p.add_argument('--split', choices=('test', 'val'), default='test')
    p.add_argument('--prompt-version', choices=('categories', 'fixed'), default='categories')
    p.add_argument('--enable-thinking', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--sources', help='Comma-separated sources within the selected tasks')
    p.add_argument('--limit', type=int, default=0, help='First N examples per task; 0 means all')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--resume', action='store_true', help='Resume a matching run in --output-dir')
    p.add_argument('--device', default='cuda:0', help='Single-device inference, e.g. cuda:0, npu:0 or cpu')
    p.add_argument('--batch-size', type=int, default=1, help='Generation batch size per GPU; try 4 on 48GB GPUs')
    p.add_argument('--merge-lora', action=argparse.BooleanOptionalAction, default=False,
                   help='Merge adapter into in-memory base weights before inference; does not write model files')
    p.add_argument('--sync-timeout', type=int, default=86400, help='Multi-GPU synchronization timeout in seconds')
    p.add_argument('--dtype', choices=('bfloat16', 'float16', 'float32'), default='bfloat16')
    p.add_argument('--attention', choices=('sdpa', 'flash_attention_2', 'eager'), default='sdpa')
    p.add_argument('--ascend-packed', action='store_true', help='Use native INT4/INT8 matmul for a local packed model')
    p.add_argument('--ascend-gdn', action='store_true', help='Use fused Ascend Gated DeltaNet kernels with BF16')
    p.add_argument('--ascend-causal-conv', action='store_true', help='Use Ascend causal convolution for BF16 inference')
    p.add_argument('--ascend-dense-mlp', action='store_true', help='Fuse gate/up projections of the dense BF16 model')
    p.add_argument('--ascend-decode-graph', action='store_true', help='Capture and replay fixed-shape Ascend decode steps')
    p.add_argument('--benchmark', action='store_true', help='Warm up each task and record steady-state generation throughput')
    p.add_argument('--min-pixels', type=int, default=16384)
    p.add_argument('--max-pixels', type=int, default=458752)
    p.add_argument('--detection-max-new-tokens', type=int, help='Default: 4096; thinking: 8192')
    p.add_argument('--classification-max-new-tokens', type=int, help='Default: 128; thinking: 8192')
    p.add_argument('--max-dets', type=int, default=100)
    p.add_argument('--execute', action='store_true')
    return p


def normalize_model(value):
    return str(Path(value).resolve()) if Path(value).exists() else value


def model_identity(args):
    identity = {'base_model': normalize_model(args.model)}
    config = Path(args.model)/'config.json'
    if config.exists():
        identity['base_config_sha256'] = file_hash(config)
    if args.adapter:
        path = args.adapter.resolve()
        files = [path/'adapter_config.json', *sorted(path.glob('adapter_model*.safetensors')),
                 *sorted(path.glob('adapter_model*.bin'))]
        if not files[0].is_file() or len(files) < 2:
            raise ValueError(f'No saved PEFT adapter found: {path}')
        identity['adapter'] = str(path)
        identity['adapter_files_sha256'] = {f.name: file_hash(f) for f in files}
    return identity


def load_packed_model(model_class, path, config, **kwargs):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5PreTrainedModel

    original_init = Qwen3_5PreTrainedModel._init_weights

    def init_weights(self, module):
        # Transformers 5.16 tries to initialize Embedding.weight before the
        # compressed-tensors loader has unpacked it.
        if hasattr(module, 'weight_packed') and not hasattr(module, 'weight'):
            return
        original_init(self, module)

    config.quantization_config = {**config.quantization_config, 'dequantize': True}
    with patch.object(Qwen3_5PreTrainedModel, '_init_weights', init_weights):
        model, info = model_class.from_pretrained(path, config=config, output_loading_info=True, **kwargs)
    unexpected = [name for name in info['unexpected_keys'] if not name.startswith('mtp.')]
    if info['missing_keys'] or info['mismatched_keys'] or unexpected:
        raise RuntimeError(f'Unexpected weight loading report: {info}')
    # The MX compressors dequantize to BF16 even when the caller requests FP16.
    # Align those matrices with the rest of the model before PEFT injection.
    dtype = kwargs['dtype']
    for module in model.modules():
        weights = getattr(getattr(module, 'quantization_scheme', None), 'weights', None)
        if weights is not None and weights.type == 'float' and module.weight.dtype != dtype:
            module.to(dtype=dtype)
    return model


def existing_predictions(path, samples):
    expected = {sample['id'] for sample in samples}
    done = set()
    if path.exists():
        for row in read_jsonl(path):
            if row['id'] not in expected or row['id'] in done:
                raise ValueError(f'Unexpected/duplicate id in existing predictions: {row["id"]}')
            done.add(row['id'])
        # Refuse torn writes instead of silently discarding output or gluing JSON lines.
        if path.stat().st_size:
            with path.open('rb') as stream:
                stream.seek(-1, 2)
                if stream.read() != b'\n':
                    raise ValueError('Prediction file lacks final newline; inspect/repair its last line before resuming')
    return done


def save_metrics(output, samples, max_dets):
    predictions = list(read_jsonl(output/'predictions.jsonl'))
    report, failures = evaluate(samples, predictions, max_dets)
    save_report(output, report, failures)
    export_understanding(output, samples, predictions)
    print('Metrics:', output/'metrics.json')
    print('Primary metrics:', json.dumps(report['primary_metrics'], ensure_ascii=False))


def prepare_batch_inputs(processor, samples, root, data_root=None, enable_thinking=False, workers=8, pool=None):
    messages = [user_messages(sample, root, data_root) for sample in samples]
    if len(messages) <= 1 or workers <= 1 or getattr(processor.tokenizer, 'padding_side', None) != 'left':
        return processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, processor_kwargs={'padding': True},
            return_dict=True, return_tensors='pt', enable_thinking=enable_thinking)
    import torch
    from transformers import BatchFeature

    def process_one(msg):
        return processor.apply_chat_template(
            [msg], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors='pt', enable_thinking=enable_thinking)

    if pool is not None:
        parts = list(pool.map(process_one, messages))
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(messages))) as local_pool:
            parts = list(local_pool.map(process_one, messages))
    pad_id = processor.tokenizer.pad_token_id
    max_len = max(part['input_ids'].shape[1] for part in parts)
    batch = len(parts)
    merged = {}
    for key in parts[0].keys():
        tensors = [part[key] for part in parts]
        if key == 'input_ids':
            out = torch.full((batch, max_len), pad_id, dtype=tensors[0].dtype)
            for i, tensor in enumerate(tensors):
                out[i, max_len - tensor.shape[1]:] = tensor[0]
            merged[key] = out
        elif key in ('attention_mask', 'mm_token_type_ids'):
            out = torch.zeros((batch, max_len), dtype=tensors[0].dtype)
            for i, tensor in enumerate(tensors):
                out[i, max_len - tensor.shape[1]:] = tensor[0]
            merged[key] = out
        else:
            merged[key] = torch.cat(tensors, dim=0)
    return BatchFeature(merged)


def generate_predictions(model, processor, samples, root, device, limit, data_root=None, enable_thinking=False,
                         decode_graphs=None, prepared_inputs=None):
    """Left-padded batch; remove prompt and each row's EOS padding independently."""
    # Some copied model directories lack generation_config.json and inherit
    # <|endoftext|> from text_config rather than the chat tokenizer's <|im_end|>.
    # Use the same stop IDs for generation and subsequent per-row trimming.
    configured_eos = model.generation_config.eos_token_id
    eos = set(configured_eos if isinstance(configured_eos, (list, tuple)) else [configured_eos])
    eos.add(processor.tokenizer.eos_token_id)
    eos.discard(None)
    if not eos:
        raise ValueError('No EOS token configured for generation')
    if prepared_inputs is None:
        prepared_inputs = prepare_batch_inputs(processor, samples, root, data_root, enable_thinking=enable_thinking)
    inputs = prepared_inputs.to(device)
    pad = processor.tokenizer.pad_token_id
    if decode_graphs is not None:
        generated = decode_graphs(inputs, limit, eos, pad)
    else:
        generated = model.generate(**inputs, max_new_tokens=limit, do_sample=False, num_beams=1,
                                   use_cache=True, synced_gpus=False, return_dict_in_generate=False,
                                   eos_token_id=sorted(eos), pad_token_id=pad)
    # One transfer per batch rather than synchronizing the GPU once per token/row.
    token_rows = generated[:, inputs.input_ids.shape[1]:].tolist()
    input_lengths = inputs.attention_mask.sum(dim=1).tolist()
    results = []
    for sample, tokens, input_length in zip(samples, token_rows, input_lengths):
        stop = next((i for i, token in enumerate(tokens) if token in eos), None)
        new_ids = tokens if stop is None else tokens[:stop+1]
        results.append(decode_prediction(processor, sample, new_ids, input_length, limit, eos, enable_thinking))
    return results


def decode_prediction(processor, sample, new_ids, input_length, limit, eos, enable_thinking):
    text = processor.decode(new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    truncated = len(new_ids) >= limit and (not new_ids or new_ids[-1] not in eos)
    raw = processor.decode(new_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    content_ids = list(new_ids)
    while content_ids and content_ids[-1] in eos:
        content_ids.pop()
    content = processor.decode(content_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    thinking, error = '', None
    if '</think>' in content:
        thinking, text = content.split('</think>', 1)
        thinking = thinking.removeprefix('<think>').strip()
        text = text.strip()
    elif enable_thinking or '<think>' in content:
        thinking, text, error = content.strip(), '', 'thinking_not_closed'
    return {'id': sample['id'], 'task': sample['task'], 'image': sample['image'],
            'images': sample.get('images', [sample['image']]),
            'source': sample['source'], 'text': text, 'error': error,
            'raw_output': raw, 'thinking': thinking,
            'input_tokens': input_length, 'output_tokens': len(new_ids),
            'truncated': truncated, 'enable_thinking': enable_thinking}


def finish_predictions(output, samples, assigned, path, rank, world, max_dets):
    # Check every worker's file before merging. Unequal shard lengths are allowed.
    if len(existing_predictions(path, assigned)) != len(assigned):
        raise ValueError(f'Incomplete prediction shard: {path}')
    if world > 1:
        import torch.distributed as dist
        dist.barrier()
    status = [None]
    if rank == 0:
        try:
            if world > 1:
                indexed = {}
                for worker in range(world):
                    shard = output/'shards'/f'predictions.rank{worker}.jsonl'
                    for row in read_jsonl(shard):
                        if row['id'] in indexed:
                            raise ValueError(f'Duplicate prediction id: {row["id"]}')
                        indexed[row['id']] = row
                if set(indexed) != {sample['id'] for sample in samples}:
                    raise ValueError('Merged prediction ids differ from selected data')
                temporary = output/'predictions.jsonl.tmp'
                with temporary.open('w', encoding='utf-8') as stream:
                    for sample in samples:
                        stream.write(json.dumps(indexed[sample['id']], ensure_ascii=False)+'\n')
                temporary.replace(output/'predictions.jsonl')
            save_metrics(output, samples, max_dets)
        except Exception as exc:
            status[0] = f'{type(exc).__name__}: {exc}'
    if world > 1:
        dist.broadcast_object_list(status, src=0)
    if status[0]:
        raise RuntimeError('Scoring failed; saved predictions can be rescored offline. '+status[0])


def main():
    p = parser()
    args = p.parse_args()
    if args.detection_max_new_tokens is None:
        args.detection_max_new_tokens = 8192 if args.enable_thinking else 4096
    if args.understanding_max_new_tokens is None:
        args.understanding_max_new_tokens = 8192 if args.enable_thinking else 128
    if args.understanding_batch_size is None:
        args.understanding_batch_size = args.batch_size
    if args.classification_max_new_tokens is None:
        args.classification_max_new_tokens = 8192 if args.enable_thinking else 128
    args.data_root = (args.data_root or args.project_root/'data').resolve()
    rank = int(os.environ.get('RANK', '0'))
    world = int(os.environ.get('WORLD_SIZE', '1'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    device = f'cuda:{local_rank}' if world > 1 else args.device
    if args.sync_timeout <= 0 or args.batch_size <= 0 or args.understanding_batch_size <= 0:
        p.error('--sync-timeout and both batch sizes must be positive')
    if args.merge_lora and args.adapter is None:
        p.error('--merge-lora requires --adapter')
    ascend_options = ('ascend_packed', 'ascend_gdn', 'ascend_causal_conv',
                      'ascend_dense_mlp', 'ascend_decode_graph')
    if any(getattr(args, name) for name in ascend_options):
        if world != 1 or not device.startswith('npu:') or args.dtype != 'bfloat16':
            p.error('Ascend acceleration requires one npu:N device and bfloat16')
    if args.ascend_packed and (args.merge_lora or not Path(args.model).is_dir()):
        p.error('--ascend-packed requires local packed weights and a separate LoRA adapter if used')
    if args.ascend_dense_mlp and (args.ascend_packed or (args.adapter and not args.merge_lora)):
        p.error('--ascend-dense-mlp requires a dense base and --merge-lora when using an adapter')
    if args.ascend_decode_graph and (not args.ascend_gdn or args.attention != 'sdpa'
                                     or (args.adapter and not args.merge_lora and not args.ascend_packed)):
        p.error('--ascend-decode-graph requires SDPA, --ascend-gdn and merged dense LoRA or native packed LoRA')
    if args.benchmark and (world != 1 or args.resume):
        p.error('--benchmark requires a fresh single-device run')
    if world > 1 and args.output_dir is None:
        p.error('Multi-GPU evaluation requires an explicit shared --output-dir')
    if world > 1 and args.execute:
        import torch
        import torch.distributed as dist
        torch.cuda.set_device(local_rank)
        dist.init_process_group('gloo', timeout=timedelta(seconds=args.sync_timeout))
    if (args.limit < 0 or args.min_pixels <= 0 or args.max_pixels < args.min_pixels
            or args.min_pixels % 1024 or args.max_pixels % 1024
            or min(args.detection_max_new_tokens, args.classification_max_new_tokens, args.understanding_max_new_tokens) <= 0 or args.max_dets < 10):
        p.error('Invalid limit, pixel range, token limit or max-dets')
    if args.resume and args.output_dir is None:
        p.error('--resume requires --output-dir')
    try:
        args.model = validate_model_reference(args.model)
    except (ValueError, FileNotFoundError) as exc:
        p.error(str(exc))
    if not args.base_only and args.adapter is None:
        p.error('Provide --adapter with a LoRA directory/checkpoint, or --base-only')
    selection = {'tasks': (['detection', 'classification', 'understanding'] if args.task == 'all' else ['detection', 'classification']) if args.task in ('all', 'both') else [args.task],
                 'split': args.split, 'prompt_version': args.prompt_version, 'limit': args.limit, 'sources': args.sources,
                 'data_root': str(args.data_root), 'domain': args.domain}
    samples = load_samples(args.project_root, **selection)
    output = (args.output_dir or args.project_root/'outputs/evaluation'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    print(json.dumps({'selection': selection, 'counts': dict(Counter(s['task'] for s in samples)),
                      'sources': dict(Counter(s['task']+'/'+s['source'] for s in samples)),
                      'model': args.model, 'adapter': str(args.adapter) if args.adapter else None,
                      'output': str(output)}, ensure_ascii=False, indent=2))
    if not args.execute:
        print('PREVIEW ONLY: checked selected JSONL/image headers; no model loaded or predictions written.')
        return
    if args.adapter:
        args.adapter = resolve_adapter(args.adapter)
    for package in ('torch', 'transformers', 'peft', 'pycocotools'):
        if importlib.util.find_spec(package) is None:
            raise RuntimeError(f'Missing server package: {package}; see requirements-eval.txt')
    metadata = {'schema_version': 3, 'model_type': 'qwen3_5', 'enable_thinking': args.enable_thinking,
                'confidence_percent': 100, 'selection': selection, 'selected_data_sha256': fingerprint(samples),
                'model': model_identity(args),
                'generation': {key: getattr(args, key) for key in (
                    'device', 'dtype', 'attention', 'min_pixels', 'max_pixels', 'batch_size', 'merge_lora',
                    'detection_max_new_tokens', 'classification_max_new_tokens', 'understanding_max_new_tokens', 'understanding_batch_size')},
                'code_sha256': {name: file_hash((Path(__file__).parent/name) if (Path(__file__).parent/name).is_file() else (PROJECT/'tools'/name)) for name in
                                ('evaluate_lora.py', 'evaluation_data.py', 'evaluate_predictions.py',
                                 'inference_protocol.py', 'data_selection.py', 'qwen35_config.py',
                                 'evaluation_report.py', 'evaluation_understanding.py', 'understanding_metrics.py')}}
    if world > 1:
        metadata['distributed'] = {'world_size': world, 'partition': 'global_index_mod_world_size'}
        metadata['generation']['device'] = 'cuda:LOCAL_RANK'
    if any(getattr(args, name) for name in ascend_options):
        metadata['generation'].update({name: getattr(args, name) for name in ascend_options})
        for folder in ('inference', 'optimization'):
            for module in sorted((PROJECT / 'quant_deploy' / folder).glob('*.py')):
                metadata['code_sha256'][str(module.relative_to(PROJECT))] = file_hash(module)
    for name in ('model_config.py', 'data.py'):
        metadata['code_sha256'][name] = file_hash(PROJECT / 'quant_deploy' / name)
    if args.benchmark:
        metadata['benchmark'] = {'warmup_per_task': 1}
    # Reject silently evaluating a category-trained adapter with fixed prompts (or vice versa).
    if args.adapter:
        training_file = args.adapter/'training_run.json'
        if not training_file.exists():
            training_file = args.adapter.parent/'training_run.json'
        if training_file.exists():
            training = json.loads(training_file.read_text(encoding='utf-8'))
            if training.get('model_type') != 'qwen3_5':
                raise ValueError('Adapter was not trained by the Qwen3.5 recipe')
            if training['prompt_version'] != args.prompt_version:
                raise ValueError('Prompt variant differs from the adapter training run')
            if normalize_model(training['model']) != normalize_model(args.model):
                if not args.allow_base_model_path_change:
                    raise ValueError(
                        f'Base model path/identifier differs from the training record. '
                        f'Training: {training["model"]!r}; current: {args.model!r}. '
                        'A path difference does not prove different weights. If this is the same base model '
                        'copied to another location/server, add --allow-base-model-path-change. '
                        'Do not use the flag to substitute another model or fine-tuned base.')
                metadata['base_model_path_override'] = {
                    'training_model': training['model'], 'current_model': args.model,
                    'reason': 'User explicitly identified a relocated base model; weight identity not verified'}
                if rank == 0:
                    print('Using relocated base model:', json.dumps(metadata['base_model_path_override'],
                                                                   ensure_ascii=False), flush=True)
            for key in ('min_pixels', 'max_pixels'):
                if training['parameters'][key] != getattr(args, key):
                    raise ValueError(f'{key} differs from training; set it to the training value')
    if args.resume:
        old = json.loads((output/'run.json').read_text(encoding='utf-8'))
        if old != metadata:
            raise ValueError('Resume rejected: model, data, code or generation settings changed')
    elif rank == 0:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f'Output directory is not empty: {output}; choose a new directory or --resume')
        output.mkdir(parents=True, exist_ok=True)
        (output/'run.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    if rank == 0 and world > 1:
        (output/'shards').mkdir(exist_ok=True)
    if world > 1:
        dist.barrier()
    assigned = samples[rank::world]
    predictions_path = output/'shards'/f'predictions.rank{rank}.jsonl' if world > 1 else output/'predictions.jsonl'
    done = existing_predictions(predictions_path, assigned)
    if len(done) == len(assigned):
        predictions_path.touch(exist_ok=True)
        finish_predictions(output, samples, assigned, predictions_path, rank, world, args.max_dets)
        return

    import torch
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration, AutoProcessor
    from peft import PeftModel

    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; use a GPU server for model evaluation')
    if device.startswith('npu:'):
        import torch_npu

        torch.npu.set_device(device)
    dtype = getattr(torch, args.dtype)
    config = AutoConfig.from_pretrained(args.model)
    validate_model_config(config.to_dict())
    quantization = getattr(config, 'quantization_config', None)
    packed = isinstance(quantization, dict) and quantization.get('quant_method') == 'compressed-tensors'
    model_kwargs = {'dtype': dtype, 'attn_implementation': args.attention, 'device_map': {'': device}}
    if args.ascend_packed:
        if not packed:
            p.error('--ascend-packed requires compressed-tensors weights')
        from quant_deploy.inference.loader import load_npu_packed_model

        model = load_npu_packed_model(Qwen3_5ForConditionalGeneration, args.model, config,
                                      device=device, attention=args.attention, adapter=args.adapter)
    elif packed:
        # PEFT needs materialized floating-point Linear weights when injecting LoRA.
        model = load_packed_model(Qwen3_5ForConditionalGeneration, args.model, config, **model_kwargs)
    else:
        model = Qwen3_5ForConditionalGeneration.from_pretrained(args.model, **model_kwargs)
    if args.adapter and not args.ascend_packed:
        model = PeftModel.from_pretrained(model, str(args.adapter.resolve()), is_trainable=False,
                                         autocast_adapter_dtype=not packed)
        if args.merge_lora:
            print(f'[rank {rank}] Merging LoRA into memory for inference...', flush=True)
            model = model.merge_and_unload(safe_merge=True)
    if args.ascend_dense_mlp:
        from quant_deploy.optimization.operator_fusion import fuse_dense_mlp, fuse_packed_norms

        fuse_dense_mlp(model)
        fuse_packed_norms(model)
    if any(getattr(args, name) for name in ascend_options):
        from quant_deploy.optimization.vision import install_ascend_vision_optimizations

        install_ascend_vision_optimizations(model)
    model.eval()
    model.config.use_cache = True
    model.config.text_config.use_cache = True
    processor = AutoProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = 'left'
    if processor.tokenizer.pad_token_id is None:
        if processor.tokenizer.eos_token_id is None:
            raise ValueError('Batched generation requires a PAD or EOS token')
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    # Match MS-SWIFT IMAGE_{MIN,MAX}_TOKEN_NUM * 32 * 32 for Qwen3.5.
    image_processor = processor.image_processor
    for key, value in [('min_pixels', args.min_pixels), ('max_pixels', args.max_pixels)]:
        if hasattr(image_processor, key):
            setattr(image_processor, key, value)
    image_processor.size['shortest_edge'] = args.min_pixels
    image_processor.size['longest_edge'] = args.max_pixels
    from importlib.metadata import version
    environment = {'created_utc': datetime.now(timezone.utc).isoformat(), 'python': sys.version,
                   'packages': {name: version(name) for name in
                                ('torch', 'transformers', 'peft', 'accelerate', 'pycocotools')}}
    if device.startswith('npu:'):
        environment['packages']['torch-npu'] = version('torch-npu')
    if rank == 0:
        (output/'environment.json').write_text(json.dumps(environment, indent=2)+'\n', encoding='utf-8')
    decode_graphs = None
    if args.ascend_decode_graph:
        from quant_deploy.optimization.decode_graph import AscendDecodeGraphs

        decode_graphs = AscendDecodeGraphs(model, causal_conv=args.ascend_causal_conv)
    synchronize = (torch.npu.synchronize if device.startswith('npu:') else torch.cuda.synchronize
                   if device.startswith('cuda') else lambda: None)
    benchmark = {}
    with predictions_path.open('a', encoding='utf-8') as stream, torch.inference_mode(), ExitStack() as kernels:
        if args.ascend_gdn:
            from quant_deploy.optimization.kernels import npu_gdn_kernels

            kernels.enter_context(npu_gdn_kernels(fast_recurrent=(args.ascend_packed or args.ascend_dense_mlp)))
        if args.ascend_causal_conv:
            from quant_deploy.optimization.kernels import npu_causal_conv_kernels

            kernels.enter_context(npu_causal_conv_kernels())
        started = time.perf_counter()
        completed = len(done)
        generated_count = output_tokens = 0
        # Keep task-specific token limits; never use labels/GT to group inputs.
        for task in ('detection', 'classification', 'understanding'):
            pending = [s for s in assigned if s['id'] not in done and s['task'] == task]
            batch_size = args.understanding_batch_size if task == 'understanding' else args.batch_size
            limit = getattr(args, task+'_max_new_tokens')
            if args.benchmark and pending:
                generate_predictions(model, processor, pending[:batch_size], args.project_root, device,
                                     limit, args.data_root, enable_thinking=args.enable_thinking,
                                     decode_graphs=decode_graphs)
                synchronize()
                benchmark[task] = {'samples': 0, 'output_tokens': 0, 'seconds': 0.0}
            batches = [pending[start:start+batch_size] for start in range(0, len(pending), batch_size)]
            with ThreadPoolExecutor(max_workers=1) as prefetch_pool, ThreadPoolExecutor(max_workers=8) as img_pool:
                next_future = None
                for idx, batch in enumerate(batches):
                    batch_start = time.perf_counter()
                    prepared = (next_future.result() if next_future is not None
                                else prepare_batch_inputs(processor, batch, args.project_root, args.data_root,
                                                          enable_thinking=args.enable_thinking, pool=img_pool))
                    if idx + 1 < len(batches):
                        next_future = prefetch_pool.submit(
                            prepare_batch_inputs, processor, batches[idx + 1], args.project_root, args.data_root,
                            args.enable_thinking, 8, img_pool)
                    else:
                        next_future = None
                    rows = generate_predictions(model, processor, batch, args.project_root, device, limit,
                                                args.data_root, enable_thinking=args.enable_thinking,
                                                decode_graphs=decode_graphs, prepared_inputs=prepared)
                    if args.benchmark:
                        synchronize()
                        stats = benchmark[task]
                        stats['seconds'] += time.perf_counter() - batch_start
                        stats['samples'] += len(rows)
                        stats['output_tokens'] += sum(row['output_tokens'] for row in rows)
                    for row in rows:
                        stream.write(json.dumps(row, ensure_ascii=False)+'\n')
                    stream.flush()
                    completed += len(rows)
                    generated_count += len(rows)
                    output_tokens += sum(row['output_tokens'] for row in rows)
                    elapsed = time.perf_counter()-started
                    print(f'[rank {rank}] {completed}/{len(assigned)} generated; '
                          f'{generated_count/elapsed:.3f} samples/s; {output_tokens/elapsed:.1f} output tokens/s', flush=True)
            if decode_graphs is not None:
                decode_graphs.clear()
            elif device.startswith('npu:'):
                torch.npu.empty_cache()
    if args.benchmark:
        overall = {key: sum(stats[key] for stats in benchmark.values()) for key in ('seconds', 'samples', 'output_tokens')}
        report = {'overall': overall, 'tasks': benchmark}
        if decode_graphs is not None:
            report['decode_graph_replays'] = decode_graphs.replay_count
        for stats in [overall, *benchmark.values()]:
            stats['samples_per_second'] = stats['samples'] / stats['seconds']
            stats['output_tokens_per_second'] = stats['output_tokens'] / stats['seconds']
        (output/'benchmark.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    finish_predictions(output, samples, assigned, predictions_path, rank, world, args.max_dets)


if __name__ == '__main__':
    try:
        main()
    finally:
        if 'torch.distributed' in sys.modules:
            import torch.distributed as dist
            if dist.is_initialized():
                dist.destroy_process_group()

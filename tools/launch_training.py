"""Qwen3.5 LoRA via Qwen-recommended MS-SWIFT; CPU preview unless --execute."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from evaluation_data import PROJECT, file_hash, read_jsonl
from data_build.prepare_swift_data import export, source_path
from data_selection import selected_tasks, selected_sources, load_catalog
from lora_scope import add_scope_arguments, select_scope
from qwen35_config import DEFAULT_MODEL, MODEL_TYPE, latest_checkpoint, validate_checkpoint, output_name, validate_model_reference, resolve_adapter


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.set_defaults(stage='lora')
    p.add_argument('--tasks', default='classification,detection')
    p.add_argument('--sources', help='Comma-separated dataset sources; omitted means all sources of selected tasks')
    p.add_argument('--list-data', action='store_true', help='List available task/source names without loading a model')
    p.add_argument('--project-root', type=Path, default=PROJECT)
    p.add_argument('--data-root', type=Path, help='Directory containing classification/ and/or detection/; default: project-root/data')
    p.add_argument('--model', default=os.environ.get('MODEL_PATH', DEFAULT_MODEL))
    p.add_argument('--nproc', type=int, default=int(os.environ.get('NPROC_PER_NODE', '1')))
    p.add_argument('--port', type=int, default=29501)
    p.add_argument('--prompt-version', choices=('fixed', 'categories'), default='categories')
    p.add_argument('--enable-thinking', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--output-dir', type=Path)
    resume = p.add_mutually_exclusive_group()
    resume.add_argument('--resume', action='store_true')
    resume.add_argument('--resume-from-checkpoint', type=Path)
    p.add_argument('--init-adapter', type=Path,
                   help='Initialize a new stage from local LoRA weights; reset optimizer/scheduler/step. Use a new output directory.')
    p.add_argument('--epochs', type=float, default=1)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--gradient-accumulation-steps', type=int, default=8)
    p.add_argument('--learning-rate', type=float, default=1e-5)
    p.add_argument('--lora-r', type=int, default=64)
    p.add_argument('--lora-alpha', type=int, default=128)
    p.add_argument('--lora-dropout', type=float, default=.05)
    p.add_argument('--lora-last-n-layers', type=int, default=0,
                   help='Add LoRA only to the last N language blocks; 0 means all (default). N>0 requires a local model directory.')
    p.add_argument('--max-steps', type=int)
    p.add_argument('--max-pixels', type=int, default=458752)
    p.add_argument('--min-pixels', type=int, default=16384)
    p.add_argument('--model-max-length', type=int, default=8192)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--save-steps', type=int, default=500)
    p.add_argument('--save-total-limit', type=int, default=2)
    p.add_argument('--logging-steps', type=int, default=10)
    p.add_argument('--seed', type=int, default=20260918)
    p.add_argument('--deepspeed', default='none', help='none (default), zero2, zero3 or a config JSON path')
    p.add_argument('--attention', choices=('sdpa', 'flash_attention_2', 'eager'), default='sdpa')
    p.add_argument('--execute', action='store_true')
    add_scope_arguments(p)
    return p


def dataset_selection(args):
    tasks = selected_tasks(args.tasks)
    sources = selected_sources(args.project_root, tasks, args.sources, args.data_root)
    return [{'task': task, 'split': 'train', 'sources': sources[task]} for task in tasks]


def output_path(args):
    suffix = f'_last{args.lora_last_n_layers}' if args.lora_last_n_layers else ''
    return (args.output_dir or args.project_root/'outputs'/(output_name(args.model, args.stage, args.prompt_version)+'_'+args.tasks.replace(',', '_')+suffix)).resolve()


def lora_layer_selection(args):
    return select_scope(args)


def training_environment(args):
    # Qwen3.5: 16px patches, spatial merge=2 => 32*32 pixels per image token.
    return {'NPROC_PER_NODE': str(args.nproc), 'MASTER_PORT': str(args.port), 'MASTER_ADDR': '127.0.0.1',
            'NNODES': '1', 'NODE_RANK': '0', 'IMAGE_MIN_TOKEN_NUM': str(args.min_pixels//1024),
            'IMAGE_MAX_TOKEN_NUM': str(args.max_pixels//1024)}


def command(args):
    values = {
        'model': args.model, 'model_type': MODEL_TYPE, 'template': 'qwen3_5',
        'tuner_type': 'lora', 'tuner_backend': 'peft', 'target_modules': 'all-linear',
        'freeze_vit': 'true', 'freeze_aligner': 'true', 'freeze_llm': 'false',
        'lora_rank': args.lora_r, 'lora_alpha': args.lora_alpha, 'lora_dropout': args.lora_dropout,
        'torch_dtype': 'bfloat16', 'attn_impl': args.attention,
        'output_dir': str(output_path(args)), 'add_version': 'false',
        'num_train_epochs': args.epochs, 'learning_rate': args.learning_rate,
        'per_device_train_batch_size': args.batch_size,
        'gradient_accumulation_steps': args.gradient_accumulation_steps,
        'gradient_checkpointing': 'true', 'gradient_checkpointing_kwargs': '{"use_reentrant": false}',
        'weight_decay': .01, 'warmup_steps': .03, 'lr_scheduler_type': 'cosine', 'max_grad_norm': 1.,
        'max_length': args.model_max_length, 'truncation_strategy': 'delete',
        'padding_free': 'false', 'packing': 'false', 'remove_unused_columns': 'false',
        'add_non_thinking_prefix': str(not args.enable_thinking).lower(),
        'enable_thinking': str(args.enable_thinking).lower(),
        'loss_scale': 'last_round', 'split_dataset_ratio': 0,
        'eval_strategy': 'no', 'report_to': 'none', 'strict': 'true',
        'dataloader_num_workers': args.workers, 'dataset_num_proc': 1,
        'logging_steps': args.logging_steps, 'save_strategy': 'steps',
        'save_steps': args.save_steps, 'save_total_limit': args.save_total_limit,
        'save_only_model': 'false', 'seed': args.seed, 'data_seed': args.seed,
        'ddp_find_unused_parameters': 'false',
    }
    layer_selection = lora_layer_selection(args)
    values["freeze_vit"] = str(not layer_selection["vision_enabled"]).lower()
    values["freeze_aligner"] = str(not layer_selection["aligner_enabled"]).lower()
    if args.init_adapter:
        # SWIFT loads the existing adapter as trainable instead of creating a new one.
        # Its saved config controls rank/alpha/dropout/target layers.
        for key in ('target_modules', 'lora_rank', 'lora_alpha', 'lora_dropout'):
            del values[key]
        values['adapters'] = str(args.init_adapter)
        values['load_args'] = 'false'
    if layer_selection['target_regex']:
        del values['target_modules']
        values['target_regex'] = layer_selection['target_regex']
    if args.deepspeed != 'none':
        values['deepspeed'] = args.deepspeed if args.deepspeed in ('zero2', 'zero3') else str(Path(args.deepspeed).resolve())
    if args.max_steps is not None:
        values['max_steps'] = args.max_steps
    # Same route as `swift sft`, using this Python environment rather than an unrelated PATH executable.
    cmd = [sys.executable, '-m', 'swift.cli.main', 'sft']
    for key, value in values.items():
        cmd.extend(['--'+key, str(value)])
    cmd.append('--dataset')
    for selection in dataset_selection(args):
        task, split = selection['task'], selection['split']
        path = str(output_path(args)/'training_data'/f'{split}_{task}.jsonl')
        cmd.append(path)
    return cmd


def run_metadata(args, cmd):
    hashes = {s['task']: file_hash(source_path(args.project_root, s['task'], s['split'], args.prompt_version, args.data_root))
              for s in dataset_selection(args)}
    ds_path = Path(args.deepspeed)
    return {'framework': 'ms-swift', 'model_type': MODEL_TYPE, 'stage': args.stage,
            'prompt_version': args.prompt_version, 'model': args.model,
            'selection': dataset_selection(args),
            'lora_layers': lora_layer_selection(args),
            'data_root': str(args.data_root),
            'parameters': {'min_pixels': args.min_pixels, 'max_pixels': args.max_pixels, 'enable_thinking': args.enable_thinking},
            'command': cmd, 'environment': training_environment(args), 'training_jsonl_sha256': hashes,
            'deepspeed_sha256': file_hash(ds_path) if ds_path.is_file() else None,
            'code_sha256': {name: file_hash(Path(__file__).parent/name) for name in
                            ('launch_training.py', 'lora_scope.py', 'data_build/prepare_swift_data.py', 'qwen35_config.py', 'data_selection.py')}}


def resume_signature(metadata):
    # Permit only operational changes; keep optimization, data and batch semantics fixed.
    ignored = {'output_dir', 'save_steps', 'save_total_limit', 'logging_steps',
               'dataloader_num_workers', 'dataset_num_proc'}
    tokens = metadata['command']
    options = {}
    index = tokens.index('sft') + 1
    while index < len(tokens) and tokens[index] != '--dataset':
        key = tokens[index].removeprefix('--')
        if key not in ignored:
            options[key] = tokens[index+1]
        index += 2
    return {'options': options, 'model': metadata['model'], 'prompt_version': metadata['prompt_version'],
            'selection': metadata.get('selection'), 'data': metadata['training_jsonl_sha256'],
            'data_root': metadata.get('data_root'),
            'nproc': metadata['environment']['NPROC_PER_NODE'],
            'deepspeed': metadata['deepspeed_sha256'], 'versions': metadata['versions']}


def main():
    p = parser()
    args = p.parse_args()
    args.project_root = args.project_root.resolve()
    args.data_root = (args.data_root or args.project_root/'data').resolve()
    if args.list_data:
        catalog = load_catalog(args.project_root, args.data_root)
        print(json.dumps({task: sorted(catalog[task]) for task in selected_tasks(args.tasks)}, ensure_ascii=False, indent=2))
        return
    for name in ('nproc', 'epochs', 'batch_size', 'gradient_accumulation_steps', 'learning_rate',
                 'lora_r', 'lora_alpha', 'max_steps', 'max_pixels', 'min_pixels', 'model_max_length', 'save_steps',
                 'save_total_limit', 'logging_steps'):
        if getattr(args, name) is not None and getattr(args, name) <= 0:
            p.error(f'--{name.replace("_", "-")} must be positive')
    if args.workers < 0 or not 0 <= args.lora_dropout < 1:
        p.error('workers must be >=0; lora-dropout must be in [0,1)')
    if args.min_pixels > args.max_pixels or args.min_pixels % 1024 or args.max_pixels % 1024:
        p.error('Pixel limits must be multiples of 1024 with min <= max for Qwen3.5')
    try:
        args.model = validate_model_reference(args.model)
        if args.init_adapter:
            args.init_adapter = resolve_adapter(args.init_adapter)
            config = json.loads((args.init_adapter/'adapter_config.json').read_text(encoding='utf-8'))
            if config.get('peft_type') != 'LORA':
                raise ValueError('--init-adapter requires a PEFT LoRA adapter')
            if output_path(args) == args.init_adapter or output_path(args) in args.init_adapter.parents:
                raise ValueError('--init-adapter requires a new --output-dir outside the source training directory')
        cmd = command(args)
    except (ValueError, FileNotFoundError) as exc:
        p.error(str(exc))
    print('Framework: MS-SWIFT (Qwen-recommended), dense Qwen3.5 LoRA')
    print('LoRA language layers (zero-based):', json.dumps(lora_layer_selection(args)))
    if args.init_adapter and not (args.resume or args.resume_from_checkpoint):
        print('Weights-only continuation:', args.init_adapter,
              '; optimizer/scheduler/global step reset; LoRA structure inherited; epochs apply to this new stage.', flush=True)
    print('Environment:', json.dumps(training_environment(args)))
    print(shlex.join(cmd))
    if not args.execute:
        print('PREVIEW ONLY. No model downloaded, loaded or trained. --execute automatically exports SWIFT data.')
        return
    from packaging.version import Version
    requirements = {'ms-swift': ('4.5.3', '4.6'), 'transformers': ('5.16', '5.17'),
                    'peft': ('0.19', '0.21'), 'accelerate': ('1.12', '2')}
    for name, (minimum, maximum) in requirements.items():
        if not Version(minimum) <= Version(version(name)) < Version(maximum):
            raise RuntimeError(f'{name} version outside supported recipe range [{minimum}, {maximum}); see requirements')
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < args.nproc:
        raise RuntimeError('Not enough CUDA devices')
    for device in range(args.nproc):
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError('This recipe requires bf16-capable GPUs')
    metadata = run_metadata(args, cmd)
    metadata['versions'] = {name: version(name) for name in (*requirements, 'torch')}
    output = output_path(args)
    if args.resume or args.resume_from_checkpoint:
        checkpoint = validate_checkpoint(args.resume_from_checkpoint) if args.resume_from_checkpoint else latest_checkpoint(output)
        if checkpoint.parent != output:
            raise ValueError('Resume must use the original --output-dir containing the checkpoint')
        previous = json.loads((output/'training_run.json').read_text(encoding='utf-8'))
        previous.setdefault('data_root', str((args.project_root/'data').resolve()))
        if 'selection' not in previous:
            datasets = previous['command'][previous['command'].index('--dataset')+1:]
            if any('#' in value for value in datasets):
                raise ValueError('Legacy percentage-sampled runs require the original launcher; cannot infer exact selection')
            legacy_tasks = list(previous['training_jsonl_sha256'])
            all_sources = selected_sources(args.project_root, legacy_tasks)
            previous['selection'] = [{'task': task, 'split': 'train', 'sources': all_sources[task]} for task in legacy_tasks]
        if resume_signature(previous) != resume_signature(metadata):
            raise ValueError('Resume requires matching model/data/selection order/optimization/batch/package versions')
        print('Resuming checkpoint:', checkpoint, flush=True)
        print('Saved global step:', json.loads((checkpoint/'trainer_state.json').read_text())['global_step'], flush=True)
        cmd = cmd + ['--resume_from_checkpoint', str(checkpoint)]
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output is not empty: {output}; choose another directory or --resume')
    selected = dataset_selection(args)
    export(args.project_root, args.prompt_version, splits=(selected[0]['split'],), tasks=tuple(s['task'] for s in selected),
           sources={s['task']: s['sources'] for s in selected}, destination=output/'training_data', data_root=args.data_root)
    output.mkdir(parents=True, exist_ok=True)
    (output/'training_run.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    env = os.environ.copy()
    env.update(training_environment(args))
    subprocess.run(cmd, env=env, check=True)
    adapter = resolve_adapter(output)
    (output/'latest_adapter.json').write_text(json.dumps({'adapter': str(adapter)}, indent=2)+'\n', encoding='utf-8')
    print('Training complete. Adapter:', adapter)


if __name__ == '__main__':
    main()

"""CPU-only model/checkpoint guards shared by training and evaluation."""
import json
from pathlib import Path
import re

DEFAULT_MODEL = 'Qwen/Qwen3.5-9B'
MODEL_TYPE = 'qwen3_5'


def validate_model_config(config):
    if (config.get('model_type') != MODEL_TYPE or not config.get('vision_config')
            or 'Qwen3_5ForConditionalGeneration' not in config.get('architectures', [])):
        raise ValueError('Expected dense multimodal Qwen3.5 (Qwen3_5ForConditionalGeneration); '
                         'Qwen3-VL, text-only and MoE checkpoints are not this training recipe')


def validate_model_reference(model):
    path = Path(model)
    if path.exists():
        validate_model_config(json.loads((path/'config.json').read_text(encoding='utf-8')))
        return str(path.resolve())
    if not re.fullmatch(r'Qwen/Qwen3\.5-(?:0\.8|2|4|9|27)B', model):
        raise ValueError('Use Qwen/Qwen3.5-9B (or another dense Qwen3.5 size), or a local directory with config.json')
    return model


def output_name(model, stage, variant):
    name = re.sub(r'[^a-z0-9]+', '_', Path(model.rstrip('/\\')).name.lower()).strip('_')
    return f'{name}_{stage}_{variant}'


def _adapter_files(path):
    path = Path(path)
    json.loads((path/'adapter_config.json').read_text(encoding='utf-8'))
    files = list(path.glob('adapter_model*.safetensors')) + list(path.glob('adapter_model*.bin'))
    if not files or any(f.stat().st_size == 0 for f in files):
        raise ValueError(f'Missing/empty adapter weights: {path}')
    # Check safetensors headers and declared payload length without loading tensors.
    for file in files:
        if file.suffix != '.safetensors':
            continue
        with file.open('rb') as stream:
            header_length = int.from_bytes(stream.read(8), 'little')
            if not 0 < header_length < min(file.stat().st_size, 100_000_000):
                raise ValueError(f'Invalid safetensors header: {file}')
            header = json.loads(stream.read(header_length))
        offsets = [entry['data_offsets'][1] for key, entry in header.items() if key != '__metadata__']
        if not offsets or 8 + header_length + max(offsets) != file.stat().st_size:
            raise ValueError(f'Incomplete safetensors payload: {file}')
    return files


def validate_checkpoint(path):
    path = Path(path).resolve()
    _adapter_files(path)
    state = json.loads((path/'trainer_state.json').read_text(encoding='utf-8'))
    if not isinstance(state.get('global_step'), int) or state['global_step'] <= 0:
        raise ValueError(f'Invalid global_step: {path}')
    if path.name.startswith('checkpoint-') and path.name[11:].isdigit():
        if int(path.name[11:]) != state['global_step']:
            raise ValueError(f'Checkpoint directory/state step mismatch: {path}')
    ds_dirs = list(path.glob('global_step*'))
    metadata_file = path.parent/'training_run.json'
    nproc = 1
    if metadata_file.is_file():
        metadata = json.loads(metadata_file.read_text(encoding='utf-8'))
        nproc = int(metadata.get('environment', {}).get('NPROC_PER_NODE', 1))
    if ds_dirs:
        tag = (path/'latest').read_text(encoding='utf-8').strip()
        ds = path/tag
        if ds.resolve().parent != path or not ds.is_dir():
            raise ValueError(f'Invalid DeepSpeed latest tag: {path}')
        files = list(ds.glob('*optim_states.pt')) + list(ds.glob('*model_states.pt'))
        if not list(ds.glob('*optim_states.pt')) or not list(ds.glob('*model_states.pt')):
            raise ValueError(f'Missing DeepSpeed optimizer/model state: {path}')
        if len(list(ds.glob('*optim_states.pt'))) < nproc:
            raise ValueError(f'Missing DeepSpeed optimizer rank shards: {path}')
    else:
        files = [path/'optimizer.pt', path/'scheduler.pt']
    if not list(path.glob('rng_state*.pth')):
        raise ValueError(f'Missing RNG state: {path}')
    if nproc > 1 and any(not (path/f'rng_state_{rank}.pth').is_file() for rank in range(nproc)):
        raise ValueError(f'Missing per-rank RNG state: {path}')
    if any(not f.is_file() or f.stat().st_size == 0 for f in files):
        raise ValueError(f'Missing/empty training state: {path}')
    return path


def latest_checkpoint(output, resumable=True):
    import warnings
    checkpoints = sorted((p for p in Path(output).glob('checkpoint-*')
                          if p.is_dir() and p.name[11:].isdigit()),
                         key=lambda p: int(p.name[11:]), reverse=True)
    for path in checkpoints:
        try:
            if resumable:
                return validate_checkpoint(path)
            _adapter_files(path)
            return path
        except (OSError, ValueError, KeyError, TypeError) as exc:
            warnings.warn(f'Skipping incomplete checkpoint {path}: {exc}')
    raise FileNotFoundError(f'No usable checkpoint in {output}')


def resolve_adapter(path):
    path = Path(path).resolve()
    if not (path/'adapter_config.json').is_file():
        path = latest_checkpoint(path, resumable=False)
    _adapter_files(path)
    return path

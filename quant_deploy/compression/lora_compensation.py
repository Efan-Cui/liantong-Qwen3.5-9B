"""Apply AWQ scales to the independent FP16 adapter."""
import json

import torch
from safetensors.torch import load_file, save_file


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

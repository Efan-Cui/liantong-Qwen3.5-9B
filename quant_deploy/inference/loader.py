from collections import Counter
from pathlib import Path
import torch
from safetensors import safe_open
from torch import nn
from transformers import GenerationConfig

from ..optimization.ascend_linear import dequantize_embedding, AscendQuantLinear
from ..optimization.operator_fusion import fuse_quantized_mlp, fuse_attention_projections, fuse_packed_norms


def load_lora(path):
    from peft import LoraConfig

    config = LoraConfig.from_pretrained(path)
    if (config.use_dora or config.use_rslora or config.rank_pattern or config.alpha_pattern
            or config.fan_in_fan_out or config.lora_bias or config.bias != 'none'
            or config.modules_to_save or config.use_qalora or config.layer_replication
            or config.target_parameters or config.alora_invocation_tokens or config.use_bdlora):
        raise ValueError('Ascend packed inference requires a standard, fixed-rank LoRA adapter')
    with safe_open(path / 'adapter_model.safetensors', framework='pt') as weights:
        pairs = {}
        keys = set(weights.keys())
        prefix, suffix = 'base_model.model.', '.lora_A.weight'
        for key in weights.keys():
            if key.startswith(prefix) and key.endswith(suffix):
                name = key[len(prefix):-len(suffix)]
                b_key = f'{prefix}{name}.lora_B.weight'
                a, b = weights.get_tensor(key), weights.get_tensor(b_key)
                if a.shape[0] != config.r or b.shape[1] != config.r:
                    raise ValueError(f'LoRA rank differs from the adapter configuration for {name}')
                pairs[name] = (a, b, config.lora_alpha / config.r)
                keys.difference_update((key, b_key))
        if keys or not pairs:
            raise ValueError(f'Unexpected LoRA tensors: {sorted(keys)}')
    return pairs


@torch.inference_mode()
def load_npu_packed_model(model_class, path, config, *, device, attention, adapter=None):
    path = Path(path)
    quantization = config.quantization_config
    if quantization['format'] != 'pack-quantized' or config.tie_word_embeddings:
        raise ValueError('Ascend requires a pack-quantized checkpoint with untied embeddings')
    groups = {}
    for group in quantization['config_groups'].values():
        weights = group['weights']
        bits, size = weights['num_bits'], weights.get('group_size')
        if (group['format'] != 'pack-quantized' or group.get('input_activations') or group.get('output_activations')
                or weights['type'] != 'int' or not weights['symmetric'] or weights.get('dynamic')
                or (bits, weights['strategy'], size) not in ((4, 'group', 32), (4, 'group', 64),
                                                            (4, 'group', 128), (8, 'channel', None))):
            raise ValueError(f'Unsupported Ascend weight scheme: {weights}')
        for name in group['targets']:
            if name in groups:
                raise ValueError(f'Multiple quantization schemes for {name}')
            groups[name] = (bits, size or 0)

    # Instantiate the architecture without materializing its original dense weights.
    del config.quantization_config
    with torch.device('meta'):
        model = model_class._from_config(config, dtype=torch.bfloat16, attn_implementation=attention)
    # Rotary buffers are derived from config and absent from the checkpoint.
    for name, module in list(model.named_modules()):
        if name.endswith(('.rotary_emb', '.rotary_pos_emb')):
            model.set_submodule(name, type(module)(module.config).to(device))

    lora = load_lora(adapter) if adapter is not None else {}
    counts = Counter()
    with safe_open(path / 'model.safetensors', framework='pt') as weights:
        remaining = set(weights.keys())
        for name, (bits, group_size) in groups.items():
            if name.startswith('mtp.'):
                continue
            module = model.get_submodule(name)
            key = f'{name}.weight'
            rows, columns = weights.get_tensor(key + '_shape').tolist()
            packed = weights.get_tensor(key + '_packed')
            scale = weights.get_tensor(key + '_scale')
            if (module.weight.shape != (rows, columns) or packed.dtype != torch.int32
                    or packed.shape != (rows, (columns * bits + 31) // 32)
                    or scale.shape != (rows, columns // group_size if group_size else 1)
                    or (group_size and columns % group_size)):
                raise ValueError(f'Invalid packed weights for {name}')
            remaining.difference_update((key + '_shape', key + '_packed', key + '_scale'))
            if isinstance(module, nn.Embedding):
                module.weight = nn.Parameter(dequantize_embedding(packed, scale, columns, bits, group_size, device),
                                             requires_grad=False)
                continue
            if not isinstance(module, nn.Linear) or (bits == 4 and rows % 8):
                raise ValueError(f'Unsupported Ascend projection: {name}')
            bias = None
            if module.bias is not None:
                bias = weights.get_tensor(f'{name}.bias')
                remaining.remove(f'{name}.bias')
                if rows > 65472:
                    raise ValueError(f'Unexpected bias on a split projection: {name}')
            adapter_weights = lora.pop(name, None)
            if adapter_weights is not None:
                a, b, _ = adapter_weights
                if a.shape[1] != columns or b.shape[0] != rows:
                    raise ValueError(f'LoRA shape does not match {name}')
            projection = AscendQuantLinear(packed, scale, columns, bits, group_size, bias, device, adapter_weights)
            model.set_submodule(name, projection)
            counts[f'int{bits}'] += 1

        dense = {}
        for name, param in model.state_dict().items():
            if param.is_meta:
                tensor = weights.get_tensor(name)
                if tensor.shape != param.shape:
                    raise ValueError(f'Unexpected tensor shape for {name}')
                dense[name] = tensor.to(device=device, dtype=param.dtype)
                remaining.remove(name)
        model.load_state_dict(dense, strict=False, assign=True)

    remaining = {name for name in remaining if not name.startswith('mtp.')}
    meta = [name for name, data in (*model.named_parameters(), *model.named_buffers()) if data.is_meta]
    if remaining or meta or lora:
        raise ValueError(f'Incomplete Ascend model load: unexpected={sorted(remaining)}, meta={meta}, '
                         f'unused LoRA={sorted(lora)}')
    fused_mlp_count = fuse_quantized_mlp(model)
    fused_attention_count = fuse_attention_projections(model)
    fuse_packed_norms(model)
    model.requires_grad_(False).eval()
    model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    print(f'Ascend packed projections: {dict(counts)}, BF16 activations', flush=True)
    print(f'Ascend fused gate/up MLP layers: {fused_mlp_count}', flush=True)
    print(f'Ascend fused input projections in attention layers: {fused_attention_count}', flush=True)
    return model

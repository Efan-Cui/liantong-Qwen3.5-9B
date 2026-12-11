"""Native Ascend inference for the project's symmetric packed Qwen3.5 checkpoints."""

from collections import Counter, OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import importlib.util
from pathlib import Path
import time
from unittest.mock import patch

import torch
import torch_npu
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from transformers import GenerationConfig, StaticCache


def unpack_weights(packed, bits, columns):
    """Decode compressed-tensors' unsigned, low-to-high bit packing."""
    if bits == 8:
        return (packed.contiguous().view(torch.int8) ^ -128)[:, :columns]
    shifts = torch.arange(0, 32, bits, dtype=torch.int32, device=packed.device)
    codes = ((packed.unsqueeze(-1) >> shifts) & 15).reshape(packed.shape[0], -1)
    return (codes[:, :columns] - 8).to(torch.int8)


def dequantize_embedding(packed, scale, columns, bits, group_size, device):
    weights = []
    for packed_rows, scale_rows in zip(packed.split(4096), scale.split(4096)):
        rows = unpack_weights(packed_rows, bits, columns).to(device=device, dtype=torch.bfloat16)
        scales = scale_rows.to(device=device, dtype=torch.bfloat16)
        weights.append((rows.reshape(rows.shape[0], -1, group_size or columns)
                        * scales.unsqueeze(-1)).reshape_as(rows))
    return torch.cat(weights)


class AscendQuantLinear(nn.Module):
    def __init__(self, packed, scale, columns, bits, group_size, bias, device, lora):
        super().__init__()
        self.in_features = columns
        self.out_features = packed.shape[0]
        self.group_size = group_size
        self.weights = nn.ParameterList()
        self.scales = nn.ParameterList()
        # CANN accepts an output-major INT4 buffer with eight signed nibbles
        # per word. Flipping each nibble's sign bit converts the checkpoint's
        # offset-binary codes to signed INT4 without expanding the matrix.
        for packed_rows, scale_rows in zip(packed.split(65472), scale.split(65472)):
            weight = packed_rows ^ -0x77777778 if bits == 4 else unpack_weights(packed_rows, bits, columns)
            self.weights.append(nn.Parameter(weight.contiguous().to(device).T, requires_grad=False))
            self.scales.append(nn.Parameter(scale_rows.to(device=device, dtype=torch.bfloat16).T,
                                            requires_grad=False))
        self.register_buffer('bias', bias.to(device=device, dtype=torch.float32) if bias is not None else None)
        self.register_buffer('lora_a', None)
        self.register_buffer('lora_b', None)
        if lora is not None:
            a, b, scale = lora
            self.lora_a = a.to(device=device, dtype=torch.bfloat16).contiguous()
            self.lora_b = (b.float() * scale).to(device=device, dtype=torch.bfloat16).contiguous()

    def forward(self, inputs):
        # The last-token slice of batched prefill has a gap between rows.
        flat = inputs.reshape(-1, self.in_features).contiguous()
        if len(self.weights) == 1:
            output = torch_npu.npu_weight_quant_batchmatmul(
                flat, self.weights[0], self.scales[0], bias=self.bias, antiquant_group_size=self.group_size)
        else:
            output = torch.cat([
                torch_npu.npu_weight_quant_batchmatmul(flat, weight, scale, antiquant_group_size=self.group_size)
                for weight, scale in zip(self.weights, self.scales)
            ], dim=-1)
        if self.lora_a is not None:
            output.add_(F.linear(F.linear(flat, self.lora_a), self.lora_b))
        return output.reshape(*inputs.shape[:-1], self.out_features)


class AscendFusedQuantLinear(nn.Module):
    """Combine packed projections with a shared BF16 input and zero-free compact LoRA."""

    def __init__(self, projections):
        super().__init__()
        self.in_features = projections[0].in_features
        self.group_size = projections[0].group_size
        self.widths = tuple(proj.out_features for proj in projections)
        self.offsets = []
        offset = 0
        for width in self.widths:
            self.offsets.append((offset, offset + width))
            offset += width
        self.register_buffer('weight', torch.cat([proj.weights[0].T for proj in projections]).T)
        self.register_buffer('scale', torch.cat([proj.scales[0].T for proj in projections]).T)
        self.register_buffer('lora_a', None)
        self.register_buffer('lora_b_stacked', None)
        self.lora_b_parts = nn.ParameterList()
        self.lora_ranks = ()
        self.lora_uniform = False
        if projections[0].lora_a is not None:
            self.lora_a = torch.cat([proj.lora_a for proj in projections]).contiguous()
            self.lora_ranks = tuple(proj.lora_a.shape[0] for proj in projections)
            if len(set(self.widths)) == 1 and len(set(self.lora_ranks)) == 1:
                # Equal-width projections (e.g. gate_proj + up_proj) fuse into a single zero-free BMM.
                self.lora_uniform = True
                self.lora_b_stacked = torch.stack(
                    [proj.lora_b.T.contiguous() for proj in projections], dim=0
                ).contiguous()
            else:
                # Heterogeneous widths (e.g. QKV or GDN 4-way proj) avoid 67-75% block_diag zero waste.
                for proj in projections:
                    self.lora_b_parts.append(nn.Parameter(proj.lora_b.contiguous(), requires_grad=False))

    def forward_raw(self, inputs):
        flat = inputs.reshape(-1, self.in_features).contiguous()
        projected = torch_npu.npu_weight_quant_batchmatmul(
            flat, self.weight, self.scale, antiquant_group_size=self.group_size)
        if self.lora_a is not None:
            hidden = F.linear(flat, self.lora_a)
            if self.lora_uniform:
                num_parts = len(self.widths)
                rank = self.lora_ranks[0]
                batched = hidden.view(flat.shape[0], num_parts, rank).transpose(0, 1)
                delta = torch.bmm(batched, self.lora_b_stacked).transpose(0, 1).reshape(flat.shape[0], -1)
                projected.add_(delta)
            else:
                r_offset = 0
                for rank, (start, end), lora_b in zip(self.lora_ranks, self.offsets, self.lora_b_parts):
                    part = hidden[:, r_offset:r_offset + rank]
                    r_offset += rank
                    projected[:, start:end].add_(F.linear(part, lora_b))
        return projected.reshape(*inputs.shape[:-1], projected.shape[-1])

    def forward(self, inputs):
        return self.forward_raw(inputs).split(self.widths, dim=-1)


def can_fuse_projections(projections):
    if not all(isinstance(proj, AscendQuantLinear) for proj in projections):
        return False
    first = projections[0]
    return (sum(proj.out_features for proj in projections) <= 65535
            and all(len(proj.weights) == 1 and proj.bias is None and proj.out_features % 32 == 0
                    and proj.in_features == first.in_features and proj.group_size == first.group_size
                    and proj.weights[0].dtype == first.weights[0].dtype
                    and (proj.lora_a is None) == (first.lora_a is None) for proj in projections))


class AscendQuantMLP(nn.Module):
    def __init__(self, projections, down):
        super().__init__()
        self.gate_up = AscendFusedQuantLinear(projections)
        self.down_proj = down
        self.use_npu_swiglu = hasattr(torch_npu, 'npu_swiglu')

    def forward(self, inputs):
        if self.use_npu_swiglu:
            return self.down_proj(torch_npu.npu_swiglu(self.gate_up.forward_raw(inputs), dim=-1))
        gate, up = self.gate_up(inputs)
        return self.down_proj(F.silu(gate) * up)


def fuse_quantized_mlp(model):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5MLP

    count = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, Qwen3_5MLP) or module.config.hidden_act != 'silu':
            continue
        projections = (module.gate_proj, module.up_proj)
        if not can_fuse_projections(projections) or projections[0].out_features != projections[1].out_features:
            continue
        model.set_submodule(name, AscendQuantMLP(projections, module.down_proj))
        count += 1
    return count


class AscendProjectionSlice(nn.Module):
    def __init__(self, get_projections, index):
        super().__init__()
        self.get_projections = get_projections
        self.index = index

    def forward(self, inputs):
        return self.get_projections(inputs)[self.index]


def fuse_attention_projections(model):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention, Qwen3_5GatedDeltaNet

    def install(module, names, projections):
        # Scope the shared projections to one attention forward. The original
        # attention and recurrent cache code continues to receive each slice.
        results = ContextVar('packed_attention_projections', default=None)
        module.fused_input_projections = AscendFusedQuantLinear(projections)
        original_forward = module.forward

        def get_projections(inputs):
            projected = results.get()
            if projected is None:
                projected = module.fused_input_projections(inputs)
                results.set(projected)
            return projected

        @wraps(original_forward)
        def forward(*args, **kwargs):
            token = results.set(None)
            try:
                return original_forward(*args, **kwargs)
            finally:
                results.reset(token)

        for index, name in enumerate(names):
            setattr(module, name, AscendProjectionSlice(get_projections, index))
        module.forward = forward

    count = 0
    for module in list(model.modules()):
        if isinstance(module, Qwen3_5GatedDeltaNet):
            names = ('in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a')
        elif isinstance(module, Qwen3_5Attention):
            names = ('q_proj', 'k_proj', 'v_proj')
        else:
            continue
        projections = tuple(getattr(module, name) for name in names)
        if can_fuse_projections(projections):
            install(module, names, projections)
            count += 1
    return count


class AscendDenseMLP(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.register_buffer('gate_up', torch.cat((module.gate_proj.weight, module.up_proj.weight)))
        self.down_proj = module.down_proj
        self.use_npu_swiglu = hasattr(torch_npu, 'npu_swiglu')

    def forward(self, inputs):
        projected = F.linear(inputs, self.gate_up)
        if self.use_npu_swiglu:
            return self.down_proj(torch_npu.npu_swiglu(projected, dim=-1))
        gate, up = projected.chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


@torch.no_grad()
def fuse_dense_mlp(model):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5MLP

    count = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, Qwen3_5MLP) and module.config.hidden_act == 'silu':
            if any(not isinstance(proj, nn.Linear) or proj.bias is not None
                   for proj in (module.gate_proj, module.up_proj)):
                raise ValueError(f'FP MLP fusion requires dense, bias-free gate/up projections: {name}')
            model.set_submodule(name, AscendDenseMLP(module))
            count += 1
    print(f'Ascend fused BF16 gate/up MLP layers: {count}', flush=True)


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


class AscendRMSNorm(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.eps = module.eps
        self.use_gemma = (hasattr(torch_npu, 'npu_gemma_rms_norm')
                          and module.weight.dtype == torch.bfloat16)
        self.register_buffer('weight', module.weight.detach().contiguous())
        self.register_buffer('gamma', module.weight.float() + 1.0)

    def forward(self, inputs):
        if self.use_gemma and inputs.dtype == self.weight.dtype:
            return torch_npu.npu_gemma_rms_norm(inputs, self.weight, epsilon=self.eps)[0]
        normalized, _ = torch_npu.npu_rms_norm(inputs.float(), self.gamma, epsilon=self.eps)
        return normalized.to(inputs.dtype)


class AscendGatedRMSNorm(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.register_buffer('weight', module.weight.detach())
        self.eps = module.variance_epsilon

    def forward(self, inputs, gates):
        from ascend_gdn import normalize_gated

        return normalize_gated(inputs, gates, self.weight, self.eps)


class AscendNativeGatedRMSNorm(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.register_buffer('gamma', module.weight.detach().float())
        self.eps = module.variance_epsilon

    def forward(self, inputs, gates):
        normalized, _ = torch_npu.npu_rms_norm(inputs.float(), self.gamma, epsilon=self.eps)
        return (normalized * F.silu(gates.float())).to(inputs.dtype)


def fuse_packed_norms(model):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm, Qwen3_5RMSNormGated

    has_triton = importlib.util.find_spec('triton') is not None
    for name, module in list(model.named_modules()):
        if isinstance(module, Qwen3_5RMSNorm):
            model.set_submodule(name, AscendRMSNorm(module))
        elif (isinstance(module, Qwen3_5RMSNormGated) and module.activation == 'silu'
              and module.weight.dtype == torch.bfloat16 and module.weight.numel() == 128):
            model.set_submodule(name, AscendGatedRMSNorm(module) if has_triton else AscendNativeGatedRMSNorm(module))


_VISION_CU_SEQLENS_CACHE = ContextVar('ascend_vision_cu_seqlens', default=None)


def install_ascend_vision_optimizations(model, max_visual_tokens=0):
    """Install TND fusion attention, single-sync cu_seqlens cache, and optional chunked ViT forward."""
    if not (hasattr(torch_npu, 'npu_fusion_attention') and hasattr(torch_npu, 'npu_rotary_mul')):
        return 0
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionAttention, Qwen3_5VisionModel

    count = 0
    for module in model.modules():
        if not isinstance(module, Qwen3_5VisionAttention):
            continue
        original_forward = module.forward

        def make_forward(mod, orig):
            @wraps(orig)
            def fast_vision_forward(hidden_states, cu_seqlens, position_embeddings=None, max_seqlen=None, **kwargs):
                if hidden_states.dtype not in (torch.bfloat16, torch.float16) or position_embeddings is None:
                    return orig(hidden_states, cu_seqlens, position_embeddings=position_embeddings,
                                max_seqlen=max_seqlen, **kwargs)
                seq_length = hidden_states.shape[0]
                q, k, v = (
                    mod.qkv(hidden_states).reshape(seq_length, 3, mod.num_heads, -1)
                    .permute(1, 0, 2, 3).unbind(0)
                )
                cos, sin = position_embeddings
                cos4 = cos.to(q.dtype).unsqueeze(0).unsqueeze(2)
                sin4 = sin.to(q.dtype).unsqueeze(0).unsqueeze(2)
                q = torch_npu.npu_rotary_mul(q.unsqueeze(0), cos4, sin4).squeeze(0)
                k = torch_npu.npu_rotary_mul(k.unsqueeze(0), cos4, sin4).squeeze(0)
                cache = _VISION_CU_SEQLENS_CACHE.get()
                cache_key = (cu_seqlens.data_ptr(), cu_seqlens.shape[0])
                if cache is not None and cache_key in cache:
                    cu = cache[cache_key]
                else:
                    cu = cu_seqlens[1:].tolist()
                    if cache is not None:
                        cache[cache_key] = cu
                attn_output = torch_npu.npu_fusion_attention(
                    q, k, v.contiguous(),
                    head_num=mod.num_heads,
                    input_layout='TND',
                    scale=mod.scaling,
                    actual_seq_qlen=cu,
                    actual_seq_kvlen=cu,
                    sparse_mode=0,
                )[0]
                return mod.proj(attn_output.reshape(seq_length, -1).contiguous())

            return fast_vision_forward

        module.forward = make_forward(module, original_forward)
        count += 1

    # Wrap VisionModel.forward to share cu_seqlens host sync across all 27 blocks
    # and optionally split oversized visual batches into memory-bounded chunks.
    for module in model.modules():
        if not isinstance(module, Qwen3_5VisionModel):
            continue
        orig_vision_forward = module.forward

        def make_vision_wrapper(orig, token_limit):
            @wraps(orig)
            def wrapped_vision_forward(hidden_states, grid_thw, **kwargs):
                can_chunk = (
                    token_limit > 0
                    and grid_thw is not None
                    and grid_thw.shape[0] > 1
                    and hidden_states.shape[0] > token_limit
                    and not kwargs.get('output_attentions')
                    and not kwargs.get('output_hidden_states')
                )
                if not can_chunk:
                    token = _VISION_CU_SEQLENS_CACHE.set({})
                    try:
                        return orig(hidden_states, grid_thw, **kwargs)
                    finally:
                        _VISION_CU_SEQLENS_CACHE.reset(token)

                item_tokens = grid_thw.prod(-1).tolist()
                pooled_chunks = []
                idx = 0
                patch_offset = 0
                total_items = len(item_tokens)
                while idx < total_items:
                    chunk_start_idx = idx
                    chunk_patches = 0
                    while idx < total_items:
                        next_patches = item_tokens[idx]
                        if chunk_patches > 0 and chunk_patches + next_patches > token_limit:
                            break
                        chunk_patches += next_patches
                        idx += 1
                    chunk_pixels = hidden_states[patch_offset:patch_offset + chunk_patches]
                    chunk_grid = grid_thw[chunk_start_idx:idx]
                    patch_offset += chunk_patches
                    token = _VISION_CU_SEQLENS_CACHE.set({})
                    try:
                        out = orig(chunk_pixels, chunk_grid, **kwargs)
                    finally:
                        _VISION_CU_SEQLENS_CACHE.reset(token)
                    pooled_chunks.append(out.pooler_output)
                merged = torch.cat(pooled_chunks, dim=0)
                return BaseModelOutputWithPooling(last_hidden_state=None, pooler_output=merged)

            return wrapped_vision_forward

        module.forward = make_vision_wrapper(orig_vision_forward, int(max_visual_tokens or 0))
        break

    if count:
        chunk_msg = f', chunk_limit={max_visual_tokens}' if max_visual_tokens else ''
        print(f'Ascend TND vision attention + npu_rotary_mul layers: {count} (1x cu_seqlens sync{chunk_msg})', flush=True)
    return count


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


def _invert_unit_lower_triangular_block(matrix):
    """Backward-stable block-recursive inverse of unit lower-triangular (..., K, K) on NPU."""
    *batch, size, _ = matrix.shape
    strict = matrix.tril(-1)
    num_blocks = size // 2
    eye2 = torch.eye(2, dtype=matrix.dtype, device=matrix.device)
    inv_blocks = eye2 - strict.reshape(*batch, num_blocks, 2, num_blocks, 2).diagonal(dim1=-4, dim2=-2).movedim(-1, -3)
    block = 2
    while block < size:
        next_blocks = num_blocks // 2
        d11 = inv_blocks[..., 0::2, :, :]
        d22 = inv_blocks[..., 1::2, :, :]
        grid = strict.reshape(*batch, next_blocks, 2, block, next_blocks, 2, block)
        a21 = grid.diagonal(dim1=-6, dim2=-3).movedim(-1, -5)[..., 1, :, 0, :]
        b21 = -(d22 @ (a21 @ d11))
        zeros = torch.zeros_like(d11)
        inv_blocks = torch.cat((torch.cat((d11, zeros), dim=-1), torch.cat((b21, d22), dim=-1)), dim=-2)
        block *= 2
        num_blocks = next_blocks
    return inv_blocks.squeeze(-3)


@contextmanager
def npu_gdn_kernels(fast_recurrent=False):
    """Use CANN's fused Gated DeltaNet when available, else pure-NPU block-inverse + matmul GDN."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    from transformers.cache_utils import LinearAttentionLayer

    if hasattr(torch_npu, 'npu_chunk_gated_delta_rule'):
        has_triton = importlib.util.find_spec('triton') is not None
        use_fast_recurrent = bool(fast_recurrent and has_triton)
        if use_fast_recurrent:
            from ascend_gdn import decode_delta_rule

        sequence_lengths = {}
        orig_update_recurrent = LinearAttentionLayer.update_recurrent_state

        def fast_update_recurrent(self, recurrent_states, state_idx=0, **kwargs):
            if self.is_recurrent_states_initialized[state_idx] and self.recurrent_states[state_idx] is recurrent_states:
                return self.recurrent_states[state_idx]
            return orig_update_recurrent(self, recurrent_states, state_idx=state_idx, **kwargs)

        def fused_delta_rule(query, key, value, g, beta, initial_state=None, output_final_state=False,
                             use_qk_l2norm_in_kernel=False, **kwargs):
            if (use_fast_recurrent and value.shape[1] == 1 and initial_state is not None and output_final_state
                    and key.shape[-1] == value.shape[-1] == 128 and use_qk_l2norm_in_kernel
                    and value.dtype == initial_state.dtype == torch.bfloat16):
                return decode_delta_rule(query, key, value, g, beta, initial_state)
            if use_qk_l2norm_in_kernel:
                query = qwen.l2norm(query.float(), eps=1e-6).to(query.dtype)
                key = qwen.l2norm(key.float(), eps=1e-6).to(key.dtype)
            batch, length, heads, value_dim = value.shape
            if initial_state is None:
                state = value.new_zeros((batch, heads, value_dim, key.shape[-1]))
            else:
                state = initial_state.transpose(-1, -2).to(dtype=value.dtype).contiguous()
            length_key = (value.device, batch, length)
            if length_key not in sequence_lengths:
                sequence_lengths[length_key] = torch.full((batch,), length, device=value.device, dtype=torch.int32)
            # The chunk kernel accepts length 1 and retains the same state layout.
            result, state = torch_npu.npu_chunk_gated_delta_rule(
                query.flatten(0, 1).contiguous(), key.flatten(0, 1).contiguous(), value.flatten(0, 1).contiguous(),
                beta=beta.flatten(0, 1).contiguous(),
                initial_state=state, actual_seq_lengths=sequence_lengths[length_key],
                scale=key.shape[-1] ** -0.5, g=g.flatten(0, 1).contiguous())
            return result.reshape_as(value), state.transpose(-1, -2).contiguous() if output_final_state else None

        with (patch.object(qwen, 'torch_chunk_gated_delta_rule', fused_delta_rule),
              patch.object(qwen, 'torch_recurrent_gated_delta_rule', fused_delta_rule),
              patch.object(LinearAttentionLayer, 'update_recurrent_state', fast_update_recurrent)):
            yield
        return

    # Pure-NPU path for CANN 8.2.RC1 (eliminates solve_triangular CPU fallback and supports NPUGraph decode).
    upper_masks = {}

    def npu_chunk_gdn(query, key, value, g, beta, chunk_size=64, initial_state=None,
                      output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs):
        initial_dtype = query.dtype
        batch_size, sequence_length, _, k_head_dim = key.shape
        num_v_heads, v_head_dim = value.shape[-2:]
        recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
        padded_output_shape = (batch_size, num_v_heads, -1, v_head_dim)

        query, key, value, beta, decay = [
            x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
            for x in (query, key, value, beta, g)
        ]
        if use_qk_l2norm_in_kernel:
            query = qwen.l2norm(query, dim=-1, eps=1e-6)
            key = qwen.l2norm(key, dim=-1, eps=1e-6)
        query = query * (query.shape[-1] ** -0.5)

        pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
        if pad_size:
            query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
            beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))

        num_chunks = (sequence_length + pad_size) // chunk_size
        v_beta = value * beta.unsqueeze(-1)
        k_beta = key * beta.unsqueeze(-1)
        query, key, k_beta, v_beta = [
            x.reshape(x.shape[0], x.shape[1], num_chunks, chunk_size, x.shape[-1])
            for x in (query, key, k_beta, v_beta)
        ]
        decay = decay.reshape(decay.shape[0], decay.shape[1], num_chunks, chunk_size)

        dev = query.device
        mask_key = (dev, chunk_size)
        if mask_key not in upper_masks:
            upper_masks[mask_key] = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=dev).triu(1)
        strictly_upper_mask = upper_masks[mask_key]

        cum_decay = decay.cumsum(dim=3)
        pairwise_decay = (cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)).masked_fill(
            strictly_upper_mask, float('-inf')).exp()
        ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
        intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
        cum_decay_exp = cum_decay.exp()
        decayed_k_beta = k_beta * cum_decay_exp.unsqueeze(-1)

        inv = _invert_unit_lower_triangular_block(ut_system)
        new_values = inv @ v_beta
        k_cumdecay = inv @ decayed_k_beta

        if initial_state is None:
            last_recurrent_state = torch.zeros(recurrent_state_shape, dtype=new_values.dtype, device=dev)
        else:
            last_recurrent_state = initial_state.to(new_values)
        core_attn_out = torch.empty_like(new_values)

        query = query * cum_decay_exp.unsqueeze(-1)
        key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
        chunk_decay = cum_decay[..., -1].exp()[..., None, None]

        for i in range(num_chunks):
            v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ last_recurrent_state
            inter_chunk_attn = query[:, :, i] @ last_recurrent_state
            core_attn_out[:, :, i] = inter_chunk_attn + intra_chunk_attn[:, :, i] @ v_new
            last_recurrent_state = last_recurrent_state * chunk_decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new

        last_recurrent_state = None if not output_final_state else last_recurrent_state
        core_attn_out = core_attn_out.reshape(padded_output_shape)[:, :, :sequence_length]
        core_attn_out = core_attn_out.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
        return core_attn_out, last_recurrent_state

    def npu_recurrent_gdn(query, key, value, g, beta, initial_state=None,
                          output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs):
        if value.shape[1] != 1 or initial_state is None:
            return npu_chunk_gdn(query, key, value, g, beta, initial_state=initial_state,
                                 output_final_state=output_final_state,
                                 use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
        initial_dtype = query.dtype
        q_t = query.squeeze(1).float()
        k_t = key.squeeze(1).float()
        v_t = value.squeeze(1).float()
        if use_qk_l2norm_in_kernel:
            q_t = q_t * torch.rsqrt((q_t * q_t).sum(dim=-1, keepdim=True) + 1e-6)
            k_t = k_t * torch.rsqrt((k_t * k_t).sum(dim=-1, keepdim=True) + 1e-6)
        q_t = q_t * (q_t.shape[-1] ** -0.5)
        decay_t = g.squeeze(1).float().exp()[..., None, None]
        beta_t = beta.squeeze(1).float().unsqueeze(-1)
        state = initial_state.float() * decay_t
        kv_mem = torch.matmul(k_t.unsqueeze(-2), state).squeeze(-2)
        delta = (v_t - kv_mem) * beta_t
        state = state + torch.matmul(k_t.unsqueeze(-1), delta.unsqueeze(-2))
        out = torch.matmul(q_t.unsqueeze(-2), state).transpose(1, 2).to(initial_dtype)
        return out, (state if output_final_state else None)

    with (patch.object(qwen, 'torch_chunk_gated_delta_rule', npu_chunk_gdn),
          patch.object(qwen, 'torch_recurrent_gated_delta_rule', npu_recurrent_gdn)):
        yield


@contextmanager
def npu_causal_conv_kernels():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    if importlib.util.find_spec('fla_npu') is not None:
        from fla_npu.ops.ascendc import npu_causal_conv1d_fn, npu_causal_conv1d_update

        weights = {}

        def packed_weight(weight):
            if weight.data_ptr() not in weights:
                weights[weight.data_ptr()] = weight.T.contiguous()
            return weights[weight.data_ptr()]

        def prefill(hidden_states, weight, bias=None, activation=None, **kwargs):
            # Keep convolution output rounding before SiLU, like the reference implementation.
            result = npu_causal_conv1d_fn(hidden_states.transpose(1, 2).contiguous(), packed_weight(weight),
                                          bias, activation=None).transpose(1, 2)
            return F.silu(result) if activation == 'silu' else result

        def decode(hidden_states, conv_state, weight, bias=None, activation=None):
            state = conv_state.transpose(1, 2)
            if state.is_contiguous() and not conv_state.is_contiguous():
                inputs = hidden_states.squeeze(-1).contiguous()
                result = npu_causal_conv1d_update(inputs, state, packed_weight(weight), bias,
                                                  out=torch.empty_like(inputs)).unsqueeze(-1)
            else:
                window = torch.cat((conv_state[..., 1:], hidden_states), dim=-1)
                conv_state.copy_(window)
                result = (window.float() * weight.float()).sum(-1, keepdim=True)
                if bias is not None:
                    result = result + bias.reshape(1, -1, 1)
                result = result.to(hidden_states.dtype)
            return F.silu(result) if activation == 'silu' else result

        with (patch.object(qwen, 'causal_conv1d_fn', prefill),
              patch.object(qwen, 'causal_conv1d_update', decode)):
            yield
        return

    # Pure-NPU decode update without Conv2D aclop (NPUGraph-capturable).
    fp32_weights = {}

    def decode_no_conv2d(hidden_states, conv_state, weight, bias=None, activation=None):
        w_key = weight.data_ptr()
        w_fp32 = fp32_weights.get(w_key)
        if w_fp32 is None:
            w_fp32 = weight.detach().float().contiguous()
            fp32_weights[w_key] = w_fp32
        window = torch.cat((conv_state[..., 1:], hidden_states), dim=-1)
        conv_state.copy_(window)
        result = (window.float() * w_fp32).sum(-1, keepdim=True)
        if bias is not None:
            result = result + bias.reshape(1, -1, 1)
        result = result.to(hidden_states.dtype)
        return F.silu(result) if activation == 'silu' else result

    with patch.object(qwen, 'causal_conv1d_update', decode_no_conv2d):
        yield


def _install_fast_static_cache_update():
    if not hasattr(torch_npu, 'scatter_update_'):
        return
    from transformers.cache_utils import StaticLayer

    if getattr(StaticLayer.update, '_ascend_scatter_patched', False):
        return
    orig_update = StaticLayer.update

    def fast_static_update(self, key_states, value_states, *args, **kwargs):
        if self.is_initialized and key_states.shape[-2] == 1 and key_states.device.type == 'npu':
            indices = self.cumulative_length.reshape(1).expand(key_states.shape[0]).contiguous()
            torch_npu.scatter_update_(self.keys, indices, key_states, axis=2)
            torch_npu.scatter_update_(self.values, indices, value_states, axis=2)
            self.cumulative_length.add_(1)
            return self.keys, self.values
        return orig_update(self, key_states, value_states, *args, **kwargs)

    fast_static_update._ascend_scatter_patched = True
    StaticLayer.update = fast_static_update


def _register_ascend_fia_attention():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if 'ascend_fia_decode' in ALL_ATTENTION_FUNCTIONS:
        return

    def ascend_fia_decode_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
        attn_output = torch_npu.npu_fused_infer_attention_score(
            query, key, value,
            num_heads=query.shape[1],
            num_key_value_heads=key.shape[1],
            input_layout='BNSD',
            scale=scaling,
            atten_mask=attention_mask,
            sparse_mode=0,
        )[0]
        return attn_output.transpose(1, 2).contiguous(), None

    ALL_ATTENTION_FUNCTIONS.register('ascend_fia_decode', ascend_fia_decode_attention)


def _round_capacity(needed):
    if needed <= 2048:
        return ((needed + 511) // 512) * 512
    return ((needed + 1023) // 1024) * 1024


class AscendDecodeGraphs:
    """Capture fixed-shape decode steps with two-tier KV capacity, bucketed batching, native FIA GQA, and LRU caching."""

    def __init__(self, model, causal_conv=False, max_cached_graphs=8, tier1_gen_budget=512,
                 batch_buckets=None, max_cache_bytes=None):
        self.model = model
        self.has_fla_conv = importlib.util.find_spec('fla_npu') is not None
        self.causal_conv = bool(causal_conv and self.has_fla_conv)
        self.eager_decode_attn = not hasattr(torch_npu, 'npu_chunk_gated_delta_rule')
        self.fia_decode_attn = (not self.eager_decode_attn
                                and hasattr(torch_npu, 'npu_fused_infer_attention_score'))
        if self.fia_decode_attn:
            _register_ascend_fia_attention()
            _install_fast_static_cache_update()
        if self.eager_decode_attn:
            torch.npu.config.allow_internal_format = False
        self.max_cached_graphs = max_cached_graphs
        self.tier1_gen_budget = tier1_gen_budget
        self.batch_buckets = tuple(sorted(set(batch_buckets))) if batch_buckets else None
        self.max_cache_bytes = int(max_cache_bytes) if max_cache_bytes else None
        self.graphs = OrderedDict()
        self.graph_bytes = {}
        self.replay_count = 0
        self.capture_count = 0

    def _estimate_plan_bytes(self, batch, capacity):
        text_cfg = getattr(self.model.config, 'text_config', self.model.config)
        layer_types = getattr(text_cfg, 'layer_types', None) or []
        num_full = sum(1 for t in layer_types if t == 'full_attention') or 8
        num_linear = sum(1 for t in layer_types if t == 'linear_attention') or 24
        kv_heads = getattr(text_cfg, 'num_key_value_heads', 4)
        head_dim = getattr(text_cfg, 'head_dim', 256)
        v_heads = getattr(text_cfg, 'linear_num_value_heads', 32)
        k_dim = getattr(text_cfg, 'linear_key_head_dim', 128)
        v_dim = getattr(text_cfg, 'linear_value_head_dim', 128)
        kv_bytes = batch * capacity * num_full * kv_heads * head_dim * 2 * 2
        gdn_bytes = batch * num_linear * v_heads * k_dim * v_dim * 4
        return kv_bytes + gdn_bytes

    def _select_bucket(self, batch):
        if not self.batch_buckets:
            return batch
        for bucket in self.batch_buckets:
            if bucket >= batch:
                return bucket
        return batch

    def clear(self):
        if self.graphs:
            self.graphs.clear()
            self.graph_bytes.clear()
            torch.npu.empty_cache()

    def _get_or_create(self, batch, capacity, device, eos_key, pad):
        key = (batch, capacity, eos_key, pad)
        plan = self.graphs.get(key)
        if plan is not None:
            self.graphs.move_to_end(key)
            return plan, False
        needed_bytes = self._estimate_plan_bytes(batch, capacity)
        evicted = False
        while self.graphs and (
            len(self.graphs) >= self.max_cached_graphs
            or (self.max_cache_bytes is not None
                and sum(self.graph_bytes.values()) + needed_bytes > self.max_cache_bytes)
        ):
            old_key, _ = self.graphs.popitem(last=False)
            self.graph_bytes.pop(old_key, None)
            evicted = True
        if evicted:
            torch.npu.empty_cache()
        plan = DecodeGraph(
            self.model, batch, capacity, device, eos_key, pad,
            eager_decode_attn=self.eager_decode_attn,
            fia_decode_attn=self.fia_decode_attn,
        )
        self.graphs[key] = plan
        self.graph_bytes[key] = needed_bytes
        return plan, True

    def _migrate_plan(self, src, batch, full_capacity, device, eos_key, pad, prompt_length, generated):
        dst, _ = self._get_or_create(batch, full_capacity, device, eos_key, pad)
        cur_pos = prompt_length + generated - 1
        for src_layer, dst_layer in zip(src.cache.layers, dst.cache.layers):
            if hasattr(src_layer, 'cumulative_length'):
                if not dst_layer.is_initialized:
                    dst_layer.lazy_initialization(src_layer.keys, src_layer.values)
                dst_layer.keys[:, :, :cur_pos, :].copy_(src_layer.keys[:, :, :cur_pos, :])
                dst_layer.values[:, :, :cur_pos, :].copy_(src_layer.values[:, :, :cur_pos, :])
                dst_layer.cumulative_length.copy_(src_layer.cumulative_length)
            else:
                src_conv = src_layer.conv_states[0]
                if not dst_layer.is_conv_states_initialized[0]:
                    dst_layer.lazy_initialization(conv_states=src_conv, state_idx=0)
                dst_layer.conv_states[0].copy_(src_conv)
                dst_layer.conv_kernel_size[0] = src_layer.conv_kernel_size[0]
                src_rec = src_layer.recurrent_states[0]
                if not dst_layer.is_recurrent_states_initialized[0]:
                    dst_layer.lazy_initialization(recurrent_states=src_rec, state_idx=0)
                dst_layer.recurrent_states[0].copy_(src_rec)
                dst_layer.has_previous_state[0] = True
        dst.valid[:, :cur_pos].copy_(src.valid[:, :cur_pos])
        dst.valid[:, cur_pos:].fill_(True)
        dst.history[:, :generated].copy_(src.history[:, :generated])
        dst.token.copy_(src.token)
        dst.unfinished.copy_(src.unfinished)
        dst.lengths.copy_(src.lengths)
        dst.index.copy_(src.index)
        dst.rope.copy_(src.rope)
        dst.position.copy_(src.position)
        return dst

    def _pad_inputs_for_bucket(self, inputs, bucket_batch, pad):
        orig_ids = inputs['input_ids']
        real_batch, seq_len = orig_ids.shape
        pad_rows = bucket_batch - real_batch
        if pad_rows <= 0:
            return inputs
        padded = dict(inputs)
        pad_ids = torch.full((pad_rows, seq_len), pad, dtype=orig_ids.dtype, device=orig_ids.device)
        padded['input_ids'] = torch.cat((orig_ids, pad_ids), dim=0)
        orig_mask = inputs['attention_mask']
        pad_mask = torch.zeros((pad_rows, seq_len), dtype=orig_mask.dtype, device=orig_mask.device)
        # Keep the last token position active on dummy rows to avoid all-zero softmax NaN during prefill.
        pad_mask[:, -1] = 1
        padded['attention_mask'] = torch.cat((orig_mask, pad_mask), dim=0)
        if 'mm_token_type_ids' in inputs and inputs['mm_token_type_ids'] is not None:
            orig_mm = inputs['mm_token_type_ids']
            pad_mm = torch.zeros((pad_rows, orig_mm.shape[1]), dtype=orig_mm.dtype, device=orig_mm.device)
            padded['mm_token_type_ids'] = torch.cat((orig_mm, pad_mm), dim=0)
        return padded

    def __call__(self, inputs, limit, eos, pad, on_first_token=None, on_step=None, force_step_one=False):
        model = self.model
        orig_input_ids = inputs['input_ids']
        real_batch, prompt_length = orig_input_ids.shape
        bucket_batch = self._select_bucket(real_batch)
        run_inputs = self._pad_inputs_for_bucket(inputs, bucket_batch, pad) if bucket_batch > real_batch else inputs
        input_ids, prompt_mask = run_inputs['input_ids'], run_inputs['attention_mask']
        eos_key = tuple(sorted(eos))
        full_capacity = _round_capacity(prompt_length + limit)
        if limit > self.tier1_gen_budget:
            capacity = min(full_capacity, _round_capacity(prompt_length + self.tier1_gen_budget))
        else:
            capacity = full_capacity
        plan, created = self._get_or_create(bucket_batch, capacity, input_ids.device, eos_key, pad)
        if not created:
            plan.cache.reset()
        if hasattr(model, 'model') and hasattr(model.model, 'rope_deltas'):
            model.model.rope_deltas = None
        first = model(**run_inputs, past_key_values=plan.cache, use_cache=True, logits_to_keep=1)
        if self.causal_conv:
            plan.prepare_conv_states()
        current = first.logits[:, -1].argmax(-1, keepdim=True)
        if on_first_token is not None:
            on_first_token(time.perf_counter())
        plan.token.copy_(current)
        plan.history[:, :1].copy_(current)
        plan.unfinished.copy_(~(current == plan.eos).any(-1, keepdim=True))
        plan.lengths.fill_(1)
        if bucket_batch > real_batch:
            plan.unfinished[real_batch:].fill_(False)
            plan.lengths[real_batch:].zero_()
        plan.index.zero_()
        plan.valid[:, :prompt_length].copy_(prompt_mask)
        plan.valid[:, prompt_length:].fill_(True)
        if bucket_batch > real_batch:
            plan.valid[real_batch:].fill_(False)
        rope_pos = prompt_mask.sum(1, keepdim=True)
        if first.rope_deltas is not None and first.rope_deltas.shape[0] == bucket_batch:
            rope_pos = rope_pos + first.rope_deltas
        plan.rope.copy_(rope_pos)
        plan.position.fill_(prompt_length)
        if on_step is not None:
            first_tokens = [[t] for t in current[:real_batch, 0].tolist()]
            unfinished_flags = plan.unfinished[:real_batch, 0].tolist()
            on_step(first_tokens, unfinished_flags, 1)
        # Adaptive EOS polling avoids wasted graph replays on short answers while amortizing host syncs
        # on long sequences; streaming mode sets force_step_one=True for single-token incremental emission.
        generated = 1
        while generated < limit and plan.unfinished[:real_batch].any().item():
            room = plan.capacity - (prompt_length + generated)
            if room <= 0:
                plan = self._migrate_plan(plan, bucket_batch, full_capacity, input_ids.device, eos_key, pad,
                                          prompt_length, generated)
                room = plan.capacity - (prompt_length + generated)
            if plan.graph is None:
                plan.capture()
                self.capture_count += 1
            max_steps = min(limit - generated, room)
            if force_step_one:
                steps = 1
            elif generated == 1:
                steps = 1
            elif generated < 8:
                steps = min(2, max_steps)
            elif generated < 32:
                steps = min(4, max_steps)
            else:
                steps = min(8, max_steps)
            prev_generated = generated
            for _ in range(steps):
                plan.graph.replay()
            self.replay_count += steps
            generated += steps
            if on_step is not None:
                step_rows = plan.history[:real_batch, prev_generated:generated].tolist()
                unfinished_flags = plan.unfinished[:real_batch, 0].tolist()
                on_step(step_rows, unfinished_flags, generated)
        final_len = int(plan.lengths[:real_batch].max().item())
        return torch.cat((orig_input_ids, plan.history[:real_batch, :final_len]), dim=1)


class DecodeGraph:
    def __init__(self, model, batch, capacity, device, eos, pad, eager_decode_attn=False, fia_decode_attn=False):
        self.model = model
        self.capacity = capacity
        self.eager_decode_attn = eager_decode_attn
        self.fia_decode_attn = fia_decode_attn
        self.cache = StaticCache(config=model.config, max_cache_len=capacity)
        self.valid = torch.zeros((batch, capacity), device=device, dtype=torch.bool)
        self.token = torch.zeros((batch, 1), device=device, dtype=torch.long)
        self.eos = torch.tensor(eos, device=device, dtype=torch.long)
        self.pad = pad
        self.history = torch.empty((batch, capacity), device=device, dtype=torch.long)
        self.unfinished = torch.empty_like(self.token, dtype=torch.bool)
        self.lengths = torch.empty_like(self.token)
        self.index = torch.zeros((1, 1), device=device, dtype=torch.long)
        self.rope = torch.zeros_like(self.token)
        self.position = torch.zeros((), device=device, dtype=torch.long)
        self.columns = torch.arange(capacity, device=device)
        self.mask_zero = torch.tensor(0.0, device=device, dtype=torch.bfloat16)
        self.mask_min = torch.tensor(torch.finfo(torch.bfloat16).min, device=device, dtype=torch.bfloat16)
        self.graph = None

    def prepare_conv_states(self):
        for layer in self.cache.layers:
            if not hasattr(layer, 'conv_states'):
                continue
            state = layer.conv_states[0]
            # The native update reads the latest width - 1 tokens from the
            # start of a channel-last buffer. Prefill writes width tokens.
            channel_last = state.transpose(1, 2)
            if not channel_last.is_contiguous():
                channel_last = channel_last.contiguous()
                layer.conv_states[0] = channel_last.transpose(1, 2)
            channel_last[:, :-1].copy_(channel_last[:, 1:].clone())

    def step(self):
        mask_bool = (self.valid & (self.columns <= self.position))[:, None, None, :]
        token = torch.where(self.unfinished, self.token, self.pad)
        if self.fia_decode_attn:
            atten_mask = ~mask_bool
            prev_attn = self.model.config.text_config._attn_implementation
            self.model.config.text_config._attn_implementation = 'ascend_fia_decode'
            try:
                output = self.model(input_ids=token, position_ids=self.rope,
                                    attention_mask={'full_attention': atten_mask, 'linear_attention': None},
                                    past_key_values=self.cache, use_cache=True, logits_to_keep=1)
            finally:
                self.model.config.text_config._attn_implementation = prev_attn
        elif self.eager_decode_attn:
            mask = torch.where(mask_bool, self.mask_zero, self.mask_min)
            prev_attn = self.model.config.text_config._attn_implementation
            self.model.config.text_config._attn_implementation = 'eager'
            try:
                output = self.model(input_ids=token, position_ids=self.rope,
                                    attention_mask={'full_attention': mask, 'linear_attention': None},
                                    past_key_values=self.cache, use_cache=True, logits_to_keep=1)
            finally:
                self.model.config.text_config._attn_implementation = prev_attn
        else:
            output = self.model(input_ids=token, position_ids=self.rope,
                                attention_mask={'full_attention': mask_bool, 'linear_attention': None},
                                past_key_values=self.cache, use_cache=True, logits_to_keep=1)
        current = torch.where(self.unfinished, output.logits[:, -1].argmax(-1, keepdim=True), self.pad)
        self.index.add_(1)
        self.history.scatter_(1, self.index.expand_as(current), current)
        self.lengths.add_(self.unfinished)
        self.unfinished.logical_and_(~(current == self.eos).any(-1, keepdim=True))
        self.token.copy_(current)
        self.rope.add_(1)
        self.position.add_(1)

    def capture(self):
        # Eager warmup prepares the NPU kernels. Restore the mutable decode state
        # before replay so this token is applied only once.
        states = [self.token, self.unfinished, self.lengths, self.index, self.rope, self.position]
        for layer in self.cache.layers:
            if hasattr(layer, 'cumulative_length'):
                states.append(layer.cumulative_length)
            else:
                states.extend((layer.conv_states[0], layer.recurrent_states[0]))
        saved = [state.clone() for state in states]
        self.step()
        for state, value in zip(states, saved):
            state.copy_(value)
        torch.npu.synchronize()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph):
            self.step()
        print(f'Ascend decode graph captured: batch={self.token.shape[0]}, cache={self.valid.shape[1]}', flush=True)

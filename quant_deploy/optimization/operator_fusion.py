from contextvars import ContextVar
from functools import wraps
import importlib.util
import torch
import torch_npu
from torch import nn
from torch.nn import functional as F

from .ascend_linear import AscendQuantLinear, AscendFusedQuantLinear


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
        from .gdn import normalize_gated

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

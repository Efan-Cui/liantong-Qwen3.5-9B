import torch
import torch_npu
from torch import nn
from torch.nn import functional as F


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

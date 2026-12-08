"""Ascend Triton kernels for Qwen3.5 gated RMSNorm and in-place single-token GDN."""

import torch
import triton
import triton.language as tl


@triton.jit
def gated_rms_norm(values, gates, weight, output, rows, width: tl.constexpr,
                   eps: tl.constexpr, row_tile: tl.constexpr, programs):
    cols = tl.arange(0, width)
    lane = tl.arange(0, row_tile)
    gamma = tl.load(weight + cols).to(tl.float32)
    for tile in range(tl.program_id(0) * row_tile, rows, programs * row_tile):
        row = tile + lane
        offsets = row[:, None] * width + cols[None, :]
        x = tl.load(values + offsets, row[:, None] < rows, 0).to(tl.float32)
        z = tl.load(gates + offsets, row[:, None] < rows, 0).to(tl.float32)
        scale = tl.rsqrt(tl.sum(x * x, 1) / width + eps)
        normed = (x * scale[:, None]).to(tl.bfloat16).to(tl.float32)
        weighted = (normed * gamma[None, :]).to(tl.bfloat16).to(tl.float32)
        tl.store(output + offsets, weighted * (z / (1 + tl.exp(-z))), row[:, None] < rows)


def normalize_gated(values, gates, weight, eps):
    rows, width = values.shape
    row_tile = 16
    programs = min(40, triton.cdiv(rows, row_tile))
    output = torch.empty_like(values, memory_format=torch.contiguous_format)
    gated_rms_norm[(programs,)](values.contiguous(), gates.contiguous(), weight, output, rows, width,
                                eps, row_tile, programs)
    return output


@triton.jit
def recurrent_delta(query, key, value, decay, beta, state, output,
                    head_dim: tl.constexpr, value_tile: tl.constexpr, tiles_per_head: tl.constexpr):
    # Operates in-place directly on HuggingFace's [B, H, K, V] state layout without transposing.
    tile = tl.program_id(0)
    head = tile // tiles_per_head
    keys = tl.arange(0, head_dim)
    values = (tile % tiles_per_head) * value_tile + tl.arange(0, value_tile)
    q = tl.load(query + head * head_dim + keys).to(tl.float32)
    k = tl.load(key + head * head_dim + keys).to(tl.float32)
    v = tl.load(value + head * head_dim + values).to(tl.float32)
    g = tl.exp(tl.load(decay + head))
    b = tl.load(beta + head).to(tl.float32)

    q = (q * tl.rsqrt(tl.sum(q * q, 0) + 1e-6)).to(tl.bfloat16).to(tl.float32)
    k = (k * tl.rsqrt(tl.sum(k * k, 0) + 1e-6)).to(tl.bfloat16).to(tl.float32)
    q = q * (head_dim ** -0.5)
    offsets = (head * head_dim + keys[:, None]) * head_dim + values[None, :]
    old_state = tl.load(state + offsets).to(tl.float32) * g
    correction = (v - tl.sum(old_state * k[:, None], 0)) * b
    new_state = old_state + k[:, None] * correction[None, :]
    tl.store(state + offsets, new_state)
    tl.store(output + head * head_dim + values, tl.sum(new_state * q[:, None], 0))


def decode_delta_rule(query, key, value, g, beta, state):
    batch, _, heads, head_dim = value.shape
    value_tile = 64
    tiles_per_head = head_dim // value_tile
    output = torch.empty(value.shape, device=value.device, dtype=value.dtype)
    if not state.is_contiguous():
        state = state.contiguous()
    recurrent_delta[(batch * heads * tiles_per_head,)](
        query.contiguous(), key.contiguous(), value.contiguous(), g.contiguous(), beta.contiguous(),
        state, output, head_dim, value_tile, tiles_per_head,
    )
    return output, state

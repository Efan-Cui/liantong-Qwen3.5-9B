from contextlib import contextmanager
import importlib.util
from unittest.mock import patch
import torch
import torch_npu
from torch.nn import functional as F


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
            from .gdn import decode_delta_rule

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

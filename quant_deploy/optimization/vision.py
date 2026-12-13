from contextvars import ContextVar
from functools import wraps
import torch
import torch_npu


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

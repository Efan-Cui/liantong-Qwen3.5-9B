from collections import OrderedDict
import importlib.util
import time
import torch
import torch_npu
from transformers import StaticCache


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

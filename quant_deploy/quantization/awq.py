"""AWQ scaling for the main decoder, including LoRA compensation metadata."""
import gc

import torch
from llmcompressor.modifiers.transform.awq import AWQModifier
from llmcompressor.modifiers.transform.awq.dynamic_mappings import build_hybrid_attention_mappings
from llmcompressor.modifiers.transform.awq.mappings import AWQMapping
from pydantic import PrivateAttr


def language_awq_mappings(model):
    # Scope the upstream dynamic recipe to the main decoder. The draft head
    # has similarly named projections, but normal calibration does not call it.
    mappings = build_hybrid_attention_mappings(model)
    if not mappings:
        raise ValueError('Could not build Qwen3.5 hybrid attention mappings')
    prefix = r're:^model\.language_model\..*'
    return [
        AWQMapping(prefix + mapping.smooth_layer.removeprefix('re:.*'),
                   [prefix + name.removeprefix('re:.*') for name in mapping.balance_layers])
        for mapping in mappings
    ]


class RecordAWQScales(AWQModifier):
    _scales: list = PrivateAttr(default_factory=list)

    def _compute_best_scale(self, mapping, fp16_outputs, orig_layer_weights):
        scales = super()._compute_best_scale(mapping, fp16_outputs, orig_layer_weights)
        if mapping.is_gqa or not (torch.isfinite(scales).all() and (scales > 0).all()):
            raise ValueError(f'Unsupported AWQ scaling for {mapping.smooth_name}')
        self._scales.append((mapping.smooth_name, tuple(mapping.balance_names), scales.float()))
        return scales

    def on_calibration_end(self, state, event, **kwargs):
        super().on_calibration_end(state, event, **kwargs)
        # AWQ pins its activation cache for grid search. Release reusable host
        # allocations before the independent pipeline builds the GPTQ cache.
        gc.collect()
        torch.cuda.synchronize()
        empty_host_cache = getattr(torch._C, '_host_emptyCache', None)
        if empty_host_cache is not None:
            before = torch.cuda.memory.host_memory_stats()['allocated_bytes.current']
            empty_host_cache()
            after = torch.cuda.memory.host_memory_stats()['allocated_bytes.current']
            print(f'AWQ released {(before - after) / 2**30:.2f} GiB of cached pinned host memory', flush=True)

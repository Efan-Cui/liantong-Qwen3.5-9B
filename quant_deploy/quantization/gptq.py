"""Select GPTQ targets and record any rounding fallbacks."""
from collections import Counter

import torch
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from llmcompressor.modifiers.gptq import GPTQModifier
from pydantic import PrivateAttr

from ..compression.layout import EXPECTED_COUNTS, LANGUAGE, MTP_LINEAR_COUNT, weight_bits, weight_scheme


def target_recipe(model):
    counts = Counter()
    draft_count = 0
    targets = {}
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            bits = weight_bits(name)
            if bits is not None:
                counts[bits] += 1
                draft_count += name.startswith('mtp.')
                targets.setdefault(weight_scheme(name, bits), []).append(name)
    if counts != EXPECTED_COUNTS or draft_count != MTP_LINEAR_COUNT:
        raise ValueError(f'Qwen3.5-9B layer layout differs from the recipe: {counts}')
    groups = {}
    for (bits, group_size), names in targets.items():
        # The 4304-column vision projections use channel scales, so they do not
        # require their input width to divide by an INT4 group size.
        name = f'int{bits}'
        if group_size is not None:
            name += f'_g{group_size}'
        groups[name] = QuantizationScheme(
            targets=names,
            weights=QuantizationArgs(
                num_bits=bits, type='int', symmetric=True, dynamic=False,
                strategy='group' if group_size else 'channel',
                group_size=group_size,
                observer='memoryless_minmax',
            ),
        )
    return groups


def split_gptq_groups(groups):
    # GPTQ skips embeddings and detection never calls MTP. The vocabulary head
    # also uses RTN to avoid large GPTQ solver buffers for its 248,320 rows.
    gptq_groups, fallback_groups = {}, {}
    for name, scheme in groups.items():
        gptq_targets, fallback_targets = [], []
        for target in scheme.targets:
            fallback = (
                target.startswith('mtp.')
                or target in (f'{LANGUAGE}.embed_tokens', 'lm_head')
            )
            (fallback_targets if fallback else gptq_targets).append(target)
        if gptq_targets:
            gptq_groups[name] = scheme.model_copy(update={'targets': gptq_targets})
        if fallback_targets:
            fallback_groups[name] = scheme.model_copy(update={'targets': fallback_targets})
    return gptq_groups, fallback_groups


class RecordGPTQ(GPTQModifier):
    _processed_names: set[str] = PrivateAttr(default_factory=set)
    _rtn_fallbacks: tuple[str, ...] = PrivateAttr(default=())

    def compress_module_list(self, module_list):
        super().compress_module_list(module_list)
        self._processed_names.update(self._module_names[module] for module in module_list)
        # The upstream modifier clears this list when the recipe finalizes.
        self._rtn_fallbacks = tuple(self._rtn_fallback_module_names)

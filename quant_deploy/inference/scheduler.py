"""Group requests with compatible decoding settings and a shared token budget."""

def generation_key(payload, default_max_tokens):
    return (
        int(payload.get('max_tokens') or default_max_tokens),
        float(payload.get('temperature') or 0.0),
        float(payload.get('top_p') or 1.0),
    )


def merge_inputs(features, pad_token_id):
    import torch
    from transformers import BatchFeature

    if len(features) == 1:
        return features[0]
    max_length = max(feature['input_ids'].shape[1] for feature in features)
    batch_size = len(features)
    merged = {}
    for key in set().union(*(feature.keys() for feature in features)):
        values = [feature[key] for feature in features if key in feature]
        if key in ('input_ids', 'attention_mask', 'mm_token_type_ids') and len(values) == batch_size:
            fill = pad_token_id if key == 'input_ids' else 0
            rows = []
            for feature in features:
                row = feature[key][0]
                padding = max_length - row.shape[0]
                rows.append(torch.nn.functional.pad(row, (padding, 0), value=fill))
            merged[key] = torch.stack(rows)
        elif all(torch.is_tensor(value) for value in values):
            merged[key] = torch.stack(values) if values[0].ndim == 0 else torch.cat(values, dim=0)
        elif len(values) == batch_size:
            merged[key] = values
    return BatchFeature(merged)


def split_group_by_budget(group, max_items, max_batch_tokens, default_max_tokens):
    """Split a homogeneous request group into memory-safe micro-batches."""
    batches = []
    current = []
    current_max_prompt = 0
    for item in group:
        prompt_len = int(item.get('prompt_tokens', 0))
        gen_limit = generation_key(item.get('payload') or {}, default_max_tokens)[0]
        candidate_count = len(current) + 1
        candidate_max_prompt = max(current_max_prompt, prompt_len)
        estimated_tokens = candidate_count * (candidate_max_prompt + gen_limit)
        if current and (candidate_count > max_items or (max_batch_tokens > 0 and estimated_tokens > max_batch_tokens)):
            batches.append(current)
            current = [item]
            current_max_prompt = prompt_len
        else:
            current.append(item)
            current_max_prompt = candidate_max_prompt
    if current:
        batches.append(current)
    return batches


def is_oom_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return 'out of memory' in message or 'oom' in message or 'alloc failed' in message

"""Mixed INT4/INT8 target layout shared by calibration and export checks."""

LANGUAGE = 'model.language_model'
EXPECTED_COUNTS = {4: 226, 8: 142}
INT4_GROUP_SIZE = 128
MTP_LINEAR_COUNT = 8
QA_LAYOUT = 'qa-g64'
QA_OUTPUT_PROJECTION = f'{LANGUAGE}.layers.31.mlp.down_proj'


def weight_bits(module):
    if module.startswith(f'{LANGUAGE}.layers.'):
        return 8 if '.self_attn.' in module else 4
    if module.startswith('mtp.') or module in (f'{LANGUAGE}.embed_tokens', 'lm_head'):
        return 4
    if module.startswith(('model.visual.blocks.', 'model.visual.merger.')):
        return 8
    return None


def weight_scheme(name, original_bits):
    group_size = INT4_GROUP_SIZE if original_bits == 4 else None
    if original_bits == 4 and not name.startswith('mtp.'):
        if name == QA_OUTPUT_PROJECTION:
            return 8, None
        group_size = 32 if name == 'lm_head' else 64
    return original_bits, group_size

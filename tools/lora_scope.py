"""Build explicit Qwen3.5 language/vision LoRA target regex from local config."""
import json
from pathlib import Path

def add_scope_arguments(parser):
    parser.add_argument('--language-layers', help='all, none, or zero-based indices/ranges: 0-7,24-31; overrides legacy default')
    parser.add_argument('--vision-last-n-layers', type=int, default=0, help='0 disables vision LoRA; N selects last N vision blocks')
    parser.add_argument('--vision-layers', help='all, none, or zero-based indices/ranges; alternative to vision-last-n-layers')
    parser.add_argument('--lora-aligner', action='store_true', help='Add LoRA to visual.merger linear layers; not full-parameter training')

def indices(spec, last, total, name):
    if last<0 or last>total:raise ValueError(f'{name} last-N must be between 0 and {total}')
    if spec is None:return list(range(total-last,total)) if last else []
    if spec=='all':return list(range(total))
    if spec=='none':return []
    result=set()
    for item in spec.split(','):
        bits=item.strip().split('-')
        if not all(b.isdigit() for b in bits) or len(bits) not in (1,2):raise ValueError(f'Invalid {name} layer specification: {spec}')
        start=int(bits[0]);end=int(bits[-1])
        if not 0<=start<=end<total:raise ValueError(f'{name} indices must be in 0..{total-1}')
        result.update(range(start,end+1))
    return sorted(result)

def select_scope(args):
    if args.language_layers is not None and args.lora_last_n_layers:
        raise ValueError('Use language-layers OR lora-last-n-layers')
    if args.vision_layers is not None and args.vision_last_n_layers:
        raise ValueError('Use vision-layers OR vision-last-n-layers')
    if args.init_adapter:
        if args.language_layers is not None or args.lora_last_n_layers or args.vision_layers is not None or args.vision_last_n_layers or args.lora_aligner:
            raise ValueError('init-adapter inherits saved targets; omit all layer-selection options. To change scope start a new adapter.')
        cfg=json.loads((args.init_adapter/'adapter_config.json').read_text(encoding='utf-8'))
        targets=cfg.get('target_modules')
        # Preserve target structure. Unfreeze selection here permits inherited adapters;
        # PEFT still freezes base weights. Actual target modules come from adapter config.
        if not targets:raise ValueError('Adapter has no target_modules')
        return {'inherited_from':str(args.init_adapter),'adapter_config':cfg,'target_regex':None,
                'vision_enabled':True,'aligner_enabled':True}
    path=Path(args.model)/'config.json'
    if not path.is_file():raise ValueError('Layer selection requires a local model config.json; weights are not loaded during preview')
    cfg=json.loads(path.read_text(encoding='utf-8'))
    text=cfg.get('text_config',{}).get('num_hidden_layers');vision=cfg.get('vision_config',{}).get('depth')
    if type(text) is not int or text<=0 or type(vision) is not int or vision<=0:
        raise ValueError('Expected dense Qwen3.5 text_config.num_hidden_layers and vision_config.depth')
    language=indices(args.language_layers if args.language_layers is not None else ('all' if args.lora_last_n_layers==0 else None),args.lora_last_n_layers,text,'language')
    visual=indices(args.vision_layers,args.vision_last_n_layers,vision,'vision')
    patterns=[]
    if language:
        group='|'.join(map(str,language))
        patterns.append(r'model\.language_model\.layers\.(?:'+group+r')\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)|mlp\.(?:gate_proj|up_proj|down_proj))')
    if visual:
        group='|'.join(map(str,visual))
        patterns.append(r'model\.visual\.blocks\.(?:'+group+r')\.(?:attn\.(?:qkv|proj)|mlp\.(?:linear_fc1|linear_fc2))')
    if args.lora_aligner:patterns.append(r'model\.visual\.merger\.(?:linear_fc1|linear_fc2)')
    if not patterns:raise ValueError('Select at least one language/vision layer or lora-aligner')
    return {'total_language_layers':text,'total_vision_layers':vision,'language_indices':language,'vision_indices':visual,
            'vision_enabled':bool(visual),'aligner_enabled':args.lora_aligner,'target_regex':r'^(?:'+'|'.join(patterns)+r')$'}

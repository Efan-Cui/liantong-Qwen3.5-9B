"""Read the existing Qwen JSONL files; no model/GPU dependency."""
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image
from data_selection import selected_sources, load_catalog

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from quant_deploy.data import file_hash, read_jsonl, single_image_messages as user_messages


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


def load_samples(root, tasks=('detection', 'classification'), split='test',
                 prompt_version='categories', limit=0, sources=None, data_root=None):
    """Limit applies independently to each task. Source comes from portable image paths."""
    root = Path(root).resolve()
    data_root = (Path(data_root) if data_root is not None else root/'data').resolve()
    selected = selected_sources(root, tasks, sources, data_root)
    categories = load_catalog(root, data_root)
    suffix = '_categories' if prompt_version == 'categories' else ''
    result, seen = [], set()
    for task in tasks:
        task_root = data_root/task
        global_classes = (task_root/'classes.txt').read_text(encoding='utf-8-sig').splitlines()
        kept = 0
        for row in read_jsonl(task_root/f'{split}_qwen{suffix}.jsonl'):
            relative = Path(row['image'].replace('\\', '/'))
            path = (task_root/relative).resolve()
            path.relative_to(task_root.resolve())
            # Prepared images are images/<split>/<dataset[/subset]>/<file>.
            if len(relative.parts) < 4 or relative.parts[0] != 'images':
                raise ValueError(f'Unexpected prepared image path: {relative}')
            source = '/'.join(relative.parts[2:-1])
            if source not in selected[task]:
                continue
            if limit and kept >= limit:
                break
            kept += 1
            allowed = categories[task][source] if prompt_version == 'categories' else global_classes
            conversations = row['conversations']
            if ([c['from'] for c in conversations] != ['human', 'gpt']
                    or conversations[0]['value'].count('<image>') != 1):
                raise ValueError(f'Expected single-image single-turn record: {relative}')
            with Image.open(path) as image:
                width, height = image.size
            sample = {'id': task + ':' + relative.as_posix(), 'task': task,
                      'image': relative.as_posix(), 'source': source,
                      'width': width, 'height': height, 'classes': allowed,
                      'prompt': conversations[0]['value'], 'target': conversations[1]['value']}
            if sample['id'] in seen:
                raise ValueError(f'Duplicate sample: {sample["id"]}')
            seen.add(sample['id'])
            result.append(sample)
    if not result:
        raise ValueError('No evaluation samples selected')
    return result

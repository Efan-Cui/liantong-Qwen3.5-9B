"""Read the existing Qwen JSONL files; no model/GPU dependency."""
import hashlib
import json
from pathlib import Path

from PIL import Image
from data_selection import selected_sources, load_catalog

PROJECT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f'{path}:{number}: invalid JSON') from exc


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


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


def user_messages(sample, root, data_root=None):
    """Only the question goes into generation. Never include the target answer."""
    before, after = sample['prompt'].split('<image>')
    content = []
    if before.strip():
        content.append({'type': 'text', 'text': before.strip()})
    data_root = Path(data_root) if data_root is not None else Path(root)/'data'
    content.append({'type': 'image', 'image': str((data_root/sample['task']/sample['image']).resolve())})
    if after.strip():
        content.append({'type': 'text', 'text': after.strip()})
    return [{'role': 'user', 'content': content}]

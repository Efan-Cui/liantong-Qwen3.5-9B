"""Dataset readers shared by calibration and evaluation."""
import hashlib
import json
from pathlib import Path

TASKS = ('detection', 'classification', 'understanding')
DOMAINS = ('general', 'specialized')


def domain(source):
    return 'general' if source.startswith('General_') else 'specialized'


def read_jsonl(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f'{path}:{number}: invalid JSON') from exc


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def single_image_messages(sample, root, data_root=None):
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


def user_messages(sample, root, data_root=None):
    """Only the question goes into generation. Never include the target answer."""
    if sample['task'] != 'understanding':
        return single_image_messages(sample, root, data_root)
    parts = sample['prompt'].split('<image>')
    images = sample.get('images', [sample['image']])
    if len(parts) != len(images)+1:
        raise ValueError(f'Image token count differs from image count: {sample["image"]}')
    content = []
    data_root = Path(data_root) if data_root is not None else Path(root)/'data'
    for i, part in enumerate(parts):
        if part.strip():
            content.append({'type': 'text', 'text': part.strip()})
        if i < len(images):
            content.append({'type': 'image', 'image': str((data_root/sample['task']/images[i]).resolve())})
    return [{'role': 'user', 'content': content}]

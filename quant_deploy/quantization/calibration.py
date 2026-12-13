"""Validate the calibration manifest and encode its multimodal samples."""
from collections import Counter
import json

from torch.utils.data import DataLoader

from ..data import TASKS, file_hash, read_jsonl, user_messages


def calibration_loader(directory, processor, limit, *, allow_test_calibration=False):
    manifest = json.loads((directory / 'manifest.json').read_text())
    path = directory / 'calibration.jsonl'
    expected_split = 'train+understanding-test-calibration' if allow_test_calibration else 'train'
    if manifest['split'] != expected_split or file_hash(path) != manifest['calibration_sha256']:
        raise ValueError('Calibration JSONL or split differs from the expected sample manifest')
    rows = list(read_jsonl(path))
    expected_sizes = (640, 768) if allow_test_calibration else (512,)
    if len(rows) not in expected_sizes or not 1 <= limit <= len(rows):
        raise ValueError(f'Expected a calibration size in {expected_sizes} and a valid limit')
    tasks = Counter(row.get('task', 'detection') for row in rows)
    if not tasks.keys() <= set(TASKS) or tasks != manifest.get('tasks', {'detection': len(rows)}):
        raise ValueError(f'Calibration task counts differ from the manifest: {tasks}')
    if allow_test_calibration and (tasks != {'detection': 256, 'classification': 256,
                                           'understanding': len(rows) - 512}
                                   or not manifest.get('holdout_sha256')):
        raise ValueError('Test-derived calibration requires 512 original rows, 128 or 256 QA rows, and a holdout')
    processor.image_processor.size['shortest_edge'] = 16384
    processor.image_processor.size['longest_edge'] = 458752

    def collate(batch):
        row, = batch
        prompt, answer = row['conversations']
        images = row['image'] if isinstance(row['image'], list) else [row['image']]
        sample = {'task': row.get('task', 'detection'), 'image': images[0],
                  'images': images, 'prompt': prompt['value']}
        messages = user_messages(sample, directory, directory)
        messages.append({'role': 'assistant', 'content': answer['value']})
        return dict(processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False,
            enable_thinking=False, return_dict=True, return_tensors='pt',
        ))

    return DataLoader(rows[:limit], batch_size=1, collate_fn=collate), manifest

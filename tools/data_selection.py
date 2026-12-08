"""Explicit task/source selection shared by training and evaluation."""
import json
from pathlib import Path


def selected_tasks(value):
    tasks = [part.strip() for part in value.split(',') if part.strip()]
    if not tasks or len(set(tasks)) != len(tasks) or set(tasks) - {'classification', 'detection'}:
        raise ValueError('tasks must be classification, detection, or classification,detection')
    return tasks


def load_catalog(root, data_root=None):
    local = Path(data_root)/'dataset_categories.json' if data_root is not None else None
    path = local if local is not None and local.is_file() else Path(root)/'configs/dataset_categories.json'
    return json.loads(path.read_text(encoding='utf-8'))


def selected_sources(root, tasks, value=None, data_root=None):
    catalog = load_catalog(root, data_root)
    names = [part.strip() for part in (value or '').split(',') if part.strip()]
    available = {source for task in tasks for source in catalog[task]}
    if set(names) - available:
        raise ValueError(f'Unknown sources for selected tasks: {sorted(set(names)-available)}; available: {sorted(available)}')
    result = {task: sorted(set(names) & set(catalog[task])) if names else sorted(catalog[task]) for task in tasks}
    if any(not sources for sources in result.values()):
        raise ValueError('Each selected task must have at least one selected source')
    return result


def record_source(record):
    parts = Path(record['image'].replace('\\', '/')).parts
    if len(parts) < 4 or parts[0] != 'images':
        raise ValueError(f'Unexpected image path: {record["image"]}')
    return '/'.join(parts[2:-1])

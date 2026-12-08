"""Add understanding to evaluation only; original training/data reader is untouched."""
import json
from pathlib import Path
from PIL import Image
from evaluation_data import PROJECT, read_jsonl, load_samples as load_legacy_samples, user_messages as legacy_user_messages
from data_selection import load_catalog

TASKS = ('detection', 'classification', 'understanding')
DOMAINS = ('general', 'specialized')


def domain(source):
    return 'general' if source.startswith('General_') else 'specialized'


def user_messages(sample, root, data_root=None):
    """Only the question goes into generation. Never include the target answer."""
    if sample['task'] != 'understanding':
        return legacy_user_messages(sample, root, data_root)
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


def load_samples(root, tasks=('detection', 'classification'), split='test',
                 prompt_version='categories', limit=0, sources=None, data_root=None,
                 domain='all'):
    """Read all three tasks; keep annotation metadata out of model messages."""
    if 'understanding' not in tasks and domain == 'all':
        return load_legacy_samples(root, tasks, split, prompt_version, limit, sources, data_root)
    root = Path(root).resolve()
    data_root = (Path(data_root) if data_root is not None else root/'data').resolve()
    if domain not in ('all', *DOMAINS) or limit < 0:
        raise ValueError('Invalid domain or limit')
    if set(tasks) - {'detection', 'classification', 'understanding'}:
        raise ValueError('Unknown task')
    catalog = load_catalog(root, data_root) if set(tasks)-{'understanding'} else {}
    if 'understanding' in tasks:
        catalog['understanding'] = json.loads((data_root/'understanding/sources.json').read_text(encoding='utf-8-sig'))
    requested = {s.strip() for s in (sources or '').split(',') if s.strip()}
    available = {s for task in tasks for s in catalog[task]}
    if requested - available:
        raise ValueError(f'Unknown sources: {sorted(requested-available)}')
    result = []
    for task in tasks:
        names = sorted(s for s in catalog[task] if (not requested or s in requested)
                       and (domain == 'all' or ('general' if s.startswith('General_') else 'specialized') == domain))
        if not names:
            continue
        if task != 'understanding':
            result.extend(load_legacy_samples(root, [task], split, prompt_version, limit, ','.join(names), data_root))
            continue
        task_root = data_root/task
        annotations = {}
        for a in read_jsonl(task_root/'annotations.jsonl'):
            paths = a['image'] if isinstance(a['image'], list) else [a['image']]
            key = paths[0].replace('\\', '/')
            if key in annotations:
                raise ValueError(f'Duplicate understanding annotation: {key}')
            annotations[key] = a
        suffix = '_categories' if prompt_version == 'categories' else ''
        count = 0
        for row in read_jsonl(task_root/f'{split}_qwen{suffix}.jsonl'):
            paths = row['image'] if isinstance(row['image'], list) else [row['image']]
            if not paths or any(not isinstance(p, str) for p in paths):
                raise ValueError('Expected nonempty image path(s)')
            relatives = [Path(p.replace('\\', '/')) for p in paths]
            for relative in relatives:
                (task_root/relative).resolve().relative_to(task_root.resolve())
                if relative.is_absolute() or len(relative.parts) < 4 or relative.parts[:2] != ('images', split):
                    raise ValueError(f'Unexpected image path: {relative}')
            relative = relatives[0]
            source = '/'.join(relative.parts[2:-1])
            if source not in names:
                continue
            if limit and count >= limit:
                break
            conversation = row['conversations']
            if [c['from'] for c in conversation] != ['human', 'gpt'] or conversation[0]['value'].count('<image>') != len(paths):
                raise ValueError(f'Image tokens must match image list in order: {relative}')
            meta = annotations[relative.as_posix()]
            meta_paths = meta['image'] if isinstance(meta['image'], list) else [meta['image']]
            if [p.replace('\\', '/') for p in meta_paths] != [p.as_posix() for p in relatives]:
                raise ValueError(f'Annotation image order differs: {relative}')
            if any('/'.join(p.parts[2:-1]) != source for p in relatives):
                raise ValueError(f'Mixed sources in multi-image question: {relative}')
            if meta['source'] != source or meta['task_type'] not in ('number', 'mcq', 'exact'):
                raise ValueError(f'Invalid understanding metadata: {relative}')
            answers = meta['all_answers']
            answers = answers if isinstance(answers, list) else [answers]
            if not answers or any(a is None or not str(a).strip() for a in answers):
                raise ValueError(f'Empty reference: {relative}')
            sizes = []
            for item in relatives:
                with Image.open(task_root/item) as image:
                    sizes.append(image.size)
            width, height = sizes[0]
            result.append({'id': task+':'+relative.as_posix(), 'task': task,
                           'image': relative.as_posix(), 'source': source,
                           'images': [p.as_posix() for p in relatives], 'image_sizes': sizes,
                           'width': width, 'height': height, 'classes': [],
                           'prompt': conversation[0]['value'], 'target': conversation[1]['value'],
                           'references': answers, 'task_type': meta['task_type'],
                           'group': meta['group'], 'annotation': meta})
            count += 1
    if not result:
        raise ValueError('No evaluation samples selected; check task, source, domain and split')
    if len({s['id'] for s in result}) != len(result):
        raise ValueError('Duplicate sample IDs')
    # Validate ground truth before model loading, never after hours of generation.
    import sys
    sys.path.insert(0, str(PROJECT/'test'))
    from inference_protocol import strict_json, validate_answer
    for sample in result:
        if sample['task'] != 'understanding':
            try:
                validate_answer(strict_json(sample['target']), sample)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f'Invalid GT/config for {sample["id"]}: {exc}') from exc
    return result

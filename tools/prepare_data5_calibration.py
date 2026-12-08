"""Prepare balanced detection/classification calibration from Data5 train."""

import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory

from evaluation_data import PROJECT, file_hash, read_jsonl
from evaluation_understanding import DOMAINS, TASKS, domain
from prepare_awq_calibration import SEED

DATA_ROOT = Path('/home/featurize/data/test/data_new_5')
DEFAULT_CALIBRATION = PROJECT / 'outputs/data5_calibration'
CALIBRATION_SIZE = 512
CALIBRATION_TASKS = ('detection', 'classification')
RECIPE = 'data5-specialized-balanced-v1'


def key(task, scope):
    return f'{task}/{scope}'


def index(root, task, split):
    path = root / task / f'{split}_qwen_categories.jsonl'
    if split == 'train' and not path.is_file():
        return
    for row in read_jsonl(path):
        paths = row['image'] if isinstance(row['image'], list) else [row['image']]
        images = tuple(Path(image.replace('\\', '/')) for image in paths)
        sources = {'/'.join(image.parts[2:-1]) for image in images}
        if (not images or len(sources) != 1 or (task != 'understanding' and len(images) != 1)
                or any(image.parts[:2] != ('images', split) or len(image.parts) < 4 or '..' in image.parts
                       for image in images)):
            raise ValueError(f'{path}: invalid image paths: {paths}')
        yield sources.pop(), images, row


def plan(data_root):
    test = {task: list(index(data_root, task, 'test')) for task in TASKS}
    test_counts = {key(task, scope): 0 for task in TASKS for scope in DOMAINS}
    for task, rows in test.items():
        for source, _, _ in rows:
            test_counts[key(task, domain(source))] += 1
    task_counts = {task: len(rows) for task, rows in test.items()}
    if any(not count for count in task_counts.values()):
        raise ValueError(f'Data5 is missing a test task: {task_counts}')
    quotas = {key(task, 'specialized'): CALIBRATION_SIZE // len(CALIBRATION_TASKS) for task in CALIBRATION_TASKS}

    pools = {group: defaultdict(list) for group in quotas}
    inputs = {f'data5/{task}/test': file_hash(data_root / task / 'test_qwen_categories.jsonl') for task in TASKS}
    for task in CALIBRATION_TASKS:
        path = data_root / task / 'train_qwen_categories.jsonl'
        if path.is_file():
            inputs[f'data5/{task}/train'] = file_hash(path)
        for source, images, row in index(data_root, task, 'train'):
            group = key(task, domain(source))
            if group in pools:
                pools[group][source].append((images, row))
    return test, test_counts, quotas, pools, inputs


def image_path(root, task, relative):
    task_root = (root / task).resolve()
    path = (task_root / relative).resolve()
    path.relative_to(task_root)
    return path


def image_key(relative):
    return Path(*relative.parts[2:]).with_suffix('')


def exclusions(data_root, test):
    files = {(task, image) for task, rows in test.items() for _, images, _ in rows for image in images}
    return ({image_key(image) for _, image in files},
            {file_hash(image_path(data_root, task, image)) for task, image in files})


def choose(data_root, test, quotas, pools):
    excluded_paths, seen = exclusions(data_root, test)
    rng = random.Random(SEED)
    chosen = {}
    for group, quota in quotas.items():
        if not quota:
            continue
        task, _ = group.split('/')
        queues = {source: sorted(records, key=lambda record: record[0])
                  for source, records in sorted(pools[group].items())}
        for rows in queues.values():
            rng.shuffle(rows)
        sources = deque(queues)
        picked = []
        while sources and len(picked) < quota:
            source = sources.popleft()
            while queues[source]:
                images, row = queues[source].pop()
                if any(image_key(image) in excluded_paths for image in images):
                    continue
                paths = [image_path(data_root, task, image) for image in images]
                hashes = [file_hash(path) for path in paths]
                if seen.intersection(hashes):
                    continue
                turns = row['conversations']
                if ([turn['from'] for turn in turns] != ['human', 'gpt']
                        or turns[0]['value'].count('<image>') != len(images)
                        or not turns[1]['value'].strip()):
                    raise ValueError(f'Invalid calibration conversation: {paths[0]}')
                seen.update(hashes)
                picked.append((source, images, paths, hashes, row))
                if queues[source]:
                    sources.append(source)
                break
        if len(picked) != quota:
            raise ValueError(f'{group}: only {len(picked)} independent samples after deduplication; need {quota}')
        chosen[group] = deque(picked)
    return chosen


def prepare(data_root, output, check_only=False):
    test, test_counts, quotas, pools, inputs = plan(data_root)
    available = {group: sum(map(len, sources.values())) for group, sources in pools.items()}
    print(json.dumps({'test': test_counts, 'quotas': quotas, 'train_candidates': available}, indent=2), flush=True)
    shortages = [f'{group}: {available[group]} candidates, need {quota}'
                 for group, quota in quotas.items() if available[group] < quota]
    if shortages:
        raise ValueError('Not enough Data5 specialized train candidates: ' + '; '.join(shortages))
    if check_only:
        return
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Calibration directory is not empty: {output}')
    chosen = choose(data_root, test, quotas, pools)
    # Alternate tasks so a limited calibration run still sees both tasks.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.data5-calibration-') as tmp:
        stage = Path(tmp) / 'calibration'
        rows, records = [], []
        while any(chosen.values()):
            for group in quotas:
                if not chosen[group]:
                    continue
                task, scope = group.split('/')
                source, images, origins, hashes, row = chosen[group].popleft()
                staged = [Path('images', 'train', 'data5', *image.parts[2:]) for image in images]
                files = []
                for orig, destination, digest in zip(origins, staged, hashes):
                    path = stage / task / destination
                    if not path.exists():
                        path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(orig, path)
                    if file_hash(path) != digest:
                        raise ValueError(f'Image changed during staging: {orig}')
                    files.append({'image': destination.as_posix(), 'sha256': digest})
                paths = [item['image'] for item in files]
                rows.append({**row, 'task': task, 'image': paths if isinstance(row['image'], list) else paths[0]})
                records.append({'task': task, 'domain': scope, 'source': source,
                                'dataset': 'data5', 'images': files})
        path = stage / 'calibration.jsonl'
        path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
        metadata = {'recipe': RECIPE, 'split': 'train', 'seed': SEED, 'input_sha256': inputs,
                    'test_counts': test_counts, 'quotas': quotas, 'samples': len(rows), 'records': records,
                    'tasks': dict(Counter(row['task'] for row in rows)), 'calibration_sha256': file_hash(path)}
        (stage / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
        stage.rename(output)
    return metadata


def validate(data_root, output):
    test, test_counts, quotas, pools, inputs = plan(data_root)
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    path = output / 'calibration.jsonl'
    rows = list(read_jsonl(path))
    records = manifest['records']
    if (manifest['recipe'] != RECIPE or manifest['split'] != 'train' or manifest['seed'] != SEED
            or manifest['input_sha256'] != inputs or manifest['test_counts'] != test_counts
            or manifest['quotas'] != quotas or manifest['samples'] != len(rows)
            or len(rows) != len(records) or len(rows) != CALIBRATION_SIZE
            or manifest['calibration_sha256'] != file_hash(path)
            or manifest['tasks'] != Counter(row['task'] for row in rows)
            or Counter(key(record['task'], record['domain']) for record in records) != Counter(quotas)):
        raise ValueError('Calibration does not match the current Data5 inputs and quotas')
    excluded_paths, seen = exclusions(data_root, test)
    candidates = {group: {(source, images): row
                          for source, entries in sources.items() for images, row in entries}
                  for group, sources in pools.items()}
    for row, record in zip(rows, records):
        files = record['images']
        paths = row['image'] if isinstance(row['image'], list) else [row['image']]
        if (not files or row['task'] != record['task'] or domain(record['source']) != record['domain']
                or paths != [item['image'] for item in files]):
            raise ValueError(f'Calibration image manifest does not match row: {paths}')
        relatives = [Path(item) for item in paths]
        if record['dataset'] != 'data5' or any(
                item.parts[:3] != ('images', 'train', 'data5') or '..' in item.parts for item in relatives):
            raise ValueError(f'Invalid staged calibration path: {paths}')
        original = tuple(Path('images', 'train', *item.parts[3:]) for item in relatives)
        lookup = (record['source'], original)
        group = key(row['task'], record['domain'])
        if lookup not in candidates[group] or any(image_key(image) in excluded_paths for image in original):
            raise ValueError(f'Calibration row does not match an independent train candidate: {paths}')
        origin_row = candidates[group][lookup]
        if row['conversations'] != origin_row['conversations']:
            raise ValueError(f'Calibration conversation differs from the training row: {paths}')
        digests = set()
        for item, original_image in zip(files, original):
            digest = item['sha256']
            if (digest in seen
                    or file_hash(image_path(output, row['task'], Path(item['image']))) != digest
                    or file_hash(image_path(data_root, row['task'], original_image)) != digest):
                raise ValueError(f'Duplicate or changed calibration image: {item["image"]}')
            digests.add(digest)
        seen.update(digests)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument('--check-only', action='store_true', help='Print quotas and raw candidate counts; write nothing')
    args = parser.parse_args()
    try:
        prepare(args.data_root, args.output_dir, args.check_only)
    except ValueError as exc:
        parser.exit(1, f'{exc}\n')

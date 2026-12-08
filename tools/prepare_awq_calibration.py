"""Build Qwen3.5 AWQ calibration sets from training data only."""

import argparse
from collections import Counter, defaultdict
import errno
import json
import math
import os
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory

from evaluation_data import file_hash, read_jsonl


QUOTAS = {
    'ACDC': 61,
    'BDD100K/val_selected': 23,
    'ConstructionSafety': 34,
    'DAWN': 39,
    'ODinW-13/EgoHands': 65,
    'ODinW-13/PascalVOC': 130,
    'ODinW-13/VehiclesOpenImages': 22,
    'SHWD': 58,
    'chef1': 80,
}
SEED = 20260918
TASKS = ('detection', 'classification')
MIXED_QUOTAS = {'data3_detection': 128, 'new_data4_detection': 128, 'shared_classification': 256}


def prepare(data_root, output):
    detection = data_root.resolve() / 'detection'
    train = detection / 'train_qwen_categories.jsonl'
    groups = defaultdict(list)
    seen = set()
    for row in read_jsonl(train):
        path = Path(row['image'].replace('\\', '/'))
        if path.parts[:2] != ('images', 'train') or len(path.parts) < 4 or '..' in path.parts:
            raise ValueError(f'Unexpected training image path: {path}')
        if path in seen:
            raise ValueError(f'Duplicate training image: {path}')
        seen.add(path)
        groups['/'.join(path.parts[2:-1])].append(row)
    if groups.keys() != QUOTAS.keys():
        raise ValueError(f'Training sources differ from the calibration recipe: {sorted(groups)}')

    rng = random.Random(SEED)
    rows = [row for source, quota in QUOTAS.items() for row in rng.sample(groups[source], quota)]
    rng.shuffle(rows)
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Calibration directory is not empty: {output}')
    with TemporaryDirectory(dir=output.parent, prefix='.awq-calibration-') as staging:
        stage = Path(staging) / 'calibration'
        images = []
        for row in rows:
            relative = Path(row['image'].replace('\\', '/'))
            source = (detection / relative).resolve()
            source.relative_to(detection)
            destination = stage / 'detection' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, destination)
            row['image'] = relative.as_posix()
            images.append({'image': row['image'], 'sha256': file_hash(destination)})
        manifest = stage / 'calibration.jsonl'
        manifest.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows),
                            encoding='utf-8')
        metadata = {'split': 'train', 'seed': SEED, 'training_sha256': file_hash(train),
                    'calibration_sha256': file_hash(manifest), 'samples': len(rows),
                    'sources': dict(Counter('/'.join(Path(row['image']).parts[2:-1]) for row in rows)),
                    'images': images}
        (stage / 'manifest.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n',
                                            encoding='utf-8')
        stage.rename(output)
    print(f'Prepared {len(rows)} training samples in {output}', flush=True)


def index_split(root, task, split):
    task_root = (root / task).resolve()
    path = task_root / f'{split}_qwen_categories.jsonl'
    records = {}
    for row in read_jsonl(path):
        relative = Path(row['image'].replace('\\', '/'))
        if relative.parts[:2] != ('images', split) or len(relative.parts) < 4 or '..' in relative.parts:
            raise ValueError(f'{path}: unexpected {split} image path {relative}')
        key = Path(*relative.parts[2:])
        if key in records:
            raise ValueError(f'{path}: repeated image {key}')
        records[key] = (row, relative, task_root)
    return records


def mixed_input_hashes(data3, data4):
    return {f'{version}/{task}/{split}': file_hash(root / task / f'{split}_qwen_categories.jsonl')
            for version, root in (('data_new_3', data3), ('data_new_4', data4))
            for task in TASKS for split in ('train', 'test')}


def image_path(record):
    _, relative, task_root = record
    source = (task_root / relative).resolve()
    source.relative_to(task_root)
    return source


def stratified_sample(records, quota, rng, rejected_hashes):
    groups = defaultdict(list)
    for key, record in sorted(records.items()):
        groups[key.parent.as_posix()].append(record)
    weights = {source: math.sqrt(len(rows)) for source, rows in groups.items()}
    for rows in groups.values():
        rng.shuffle(rows)
    picked = []
    counts = Counter()
    exhausted = set()
    while len(picked) < quota:
        # Give each viable source a first slot, then temper the largest sources
        # with square-root weights as in the original detection-only recipe.
        sources = sorted(groups.keys() - exhausted)
        if not sources:
            raise ValueError(f'Only {len(picked)} eligible images for quota {quota}')
        source = max(sources, key=lambda name: (not counts[name], weights[name] / (1 + counts[name])))
        while groups[source]:
            record = groups[source].pop()
            digest = file_hash(image_path(record))
            if digest not in rejected_hashes:
                rejected_hashes.add(digest)
                counts[source] += 1
                picked.append((source, record, digest))
                break
        else:
            exhausted.add(source)
    rng.shuffle(picked)
    return picked, dict(sorted(counts.items()))


def prepare_mixed(data3, data4, output):
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Calibration directory is not empty: {output}')
    inputs = mixed_input_hashes(data3, data4)
    if inputs['data_new_3/classification/train'] != inputs['data_new_4/classification/train']:
        raise ValueError('Expected identical Data3 and Data4 classification training lists')

    test_keys = set()
    test_hashes = set()
    for root in (data3, data4):
        for task in TASKS:
            records = index_split(root, task, 'test')
            test_keys.update(records)
            test_hashes.update(file_hash(image_path(record)) for record in records.values())
    print(f'Indexed {len(test_keys)} test paths and {len(test_hashes)} distinct test image hashes', flush=True)

    det3 = index_split(data3, 'detection', 'train')
    det4 = index_split(data4, 'detection', 'train')
    cls = index_split(data4, 'classification', 'train')
    pools = (
        ('data3_detection', 'data_new_3', 'detection', det3, test_keys),
        ('new_data4_detection', 'data_new_4', 'detection', det4, test_keys | det3.keys()),
        ('shared_classification', 'data_new_4', 'classification', cls, test_keys),
    )
    rng = random.Random(SEED)
    chosen, source_counts = {}, {}
    rejected_hashes = test_hashes.copy()
    for pool, version, task, records, excluded in pools:
        eligible = {key: records[key] for key in records.keys() - excluded}
        sampled, source_counts[pool] = stratified_sample(eligible, MIXED_QUOTAS[pool], rng, rejected_hashes)
        chosen[pool] = [(pool, version, task, *entry) for entry in sampled]

    # Every four-record prefix covers both tasks and both detection versions.
    classification = chosen['shared_classification']
    ordered = [entry for i, detection in enumerate(zip(chosen['data3_detection'], chosen['new_data4_detection']))
               for entry in (detection[0], classification[2*i], detection[1], classification[2*i + 1])]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.awq-calibration-') as staging:
        stage = Path(staging) / 'calibration'
        rows, images = [], []
        for pool, version, task, source, record, digest in ordered:
            row, relative, _ = record
            staged_relative = Path(*relative.parts[:2], version, *relative.parts[2:])
            destination = stage / task / staged_relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            origin = image_path(record)
            try:
                os.link(origin, destination)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                shutil.copyfile(origin, destination)
            if file_hash(destination) != digest:
                raise ValueError(f'Image changed during calibration preparation: {origin}')
            rows.append({**row, 'image': staged_relative.as_posix(), 'task': task})
            images.append({'task': task, 'pool': pool, 'dataset': version, 'source': source,
                           'source_image': relative.as_posix(), 'image': staged_relative.as_posix(), 'sha256': digest})
        path = stage / 'calibration.jsonl'
        path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
        metadata = {'split': 'train', 'seed': SEED, 'input_sha256': inputs,
                    'calibration_sha256': file_hash(path), 'samples': len(rows),
                    'tasks': dict(Counter(row['task'] for row in rows)), 'pools': MIXED_QUOTAS,
                    'sources': source_counts, 'test_paths_excluded': len(test_keys),
                    'test_image_hashes_excluded': len(test_hashes), 'images': images}
        (stage / 'manifest.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n',
                                            encoding='utf-8')
        stage.rename(output)
    print(f'Prepared {len(rows)} mixed training samples in {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('/home/featurize/data/data_new_3'))
    parser.add_argument('--data4-root', type=Path, help='Build mixed calibration using --data-root as Data3')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.data4_root:
        if args.output_dir is None:
            parser.error('--data4-root requires an explicit --output-dir')
        prepare_mixed(args.data_root, args.data4_root, args.output_dir)
    else:
        prepare(args.data_root, args.output_dir or Path('/home/featurize/data/cla_data'))

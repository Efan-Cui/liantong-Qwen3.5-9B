"""Quantize with added Data5 QA rows, or compare the 128- and 256-row runs."""

import argparse
from collections import Counter, defaultdict
from errno import EXDEV
import fcntl
from functools import lru_cache
import json
import os
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory

from evaluation_data import PROJECT, file_hash, fingerprint, read_jsonl
from evaluation_understanding import domain, load_samples
from prepare_data5_calibration import DEFAULT_CALIBRATION, image_key, image_path, key
from prepare_awq_calibration import SEED
from run_requantization_suite import (
    ADAPTER, DATA_ROOT, DEFAULT_OUTPUT, Suite, adapter_hashes,
    read_json, selection, write_json, write_text,
)

OUTPUT = DEFAULT_OUTPUT.with_name('requant_checkpoint18396_data5_qa256')
COMPARE_OUTPUT = DEFAULT_OUTPUT.with_name('requant_checkpoint18396_data5_qa128')
COUNT = 256
SUBSET_COUNT = 128
QA = 'understanding'
ROWS = 'test_qwen_categories.jsonl'
SPLIT = 'train+understanding-test-calibration'


def image_paths(row):
    paths = row['image'] if isinstance(row['image'], list) else [row['image']]
    return tuple(Path(p.replace('\\', '/')) for p in paths)


def proportional_quotas(counts, size):
    total = sum(counts.values())
    if not 0 < size <= total:
        raise ValueError(f'Cannot sample {size} out of {total} questions')
    quota = {name: n * size // total for name, n in sorted(counts.items())}
    remainders = sorted(quota, key=lambda n: (-(counts[n] * size % total), n))
    for name in remainders[:size - sum(quota.values())]:
        quota[name] += 1
    return quota


def partition_qa(samples, image_hash, protected, size=COUNT):
    by_source = defaultdict(list)
    identities = {}
    for sample in samples:
        image_ids = set()
        for path in map(Path, sample['images']):
            image_ids.update((image_hash(QA, path), image_key(path)))
        identities[sample['id']] = image_ids
        by_source[sample['source']].append(sample)
    quota = proportional_quotas(Counter(s['source'] for s in samples), size)
    rng = random.Random(SEED)
    picked, used = set(), set()
    for source, count in quota.items():
        candidates = sorted(by_source[source], key=lambda s: s['id'])
        rng.shuffle(candidates)
        for sample in candidates:
            if not count:
                break
            image_ids = identities[sample['id']]
            if image_ids & protected or image_ids & used:
                continue
            picked.add(sample['id'])
            used.update(image_ids)
            count -= 1
        if count:
            raise ValueError(f'Not enough independent calibration candidates for {source}: short {count}')
    holdout = [s for s in samples if not identities[s['id']] & used]
    return picked, holdout, quota


def link_image(src, dst):
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except OSError as exc:
            if exc.errno != EXDEV:
                raise
            shutil.copyfile(src, dst)


def write_rows(path, rows):
    with path.open('w', encoding='utf-8') as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)


def prepare(output, full):
    original_manifest = read_json(DEFAULT_CALIBRATION / 'manifest.json')
    original_path = DEFAULT_CALIBRATION / 'calibration.jsonl'
    original_rows = list(read_jsonl(original_path))
    if (original_manifest['split'] != 'train' or file_hash(original_path) != original_manifest['calibration_sha256']
            or Counter(row['task'] for row in original_rows) != {'detection': COUNT, 'classification': COUNT}):
        raise ValueError('Original calibration is not the known 512-row train split')

    @lru_cache(maxsize=None)
    def image_hash(task, relative):
        return file_hash(image_path(DATA_ROOT, task, relative))

    # Preserve all detection/classification evaluation rows and exclude images already in calibration.
    protected = {item['sha256'] for record in original_manifest['records'] for item in record['images']}
    for s in full:
        if s['task'] != QA:
            relative = Path(s['image'])
            protected.update((image_key(relative), image_hash(s['task'], relative)))
    qa = [s for s in full if s['task'] == QA]
    picked, holdout_qa, quota = partition_qa(qa, image_hash, protected)
    holdout_ids = {s['id'] for s in holdout_qa}
    holdout_samples = [s for s in full if s['task'] != QA or s['id'] in holdout_ids]
    holdout_sha256 = fingerprint(holdout_samples)
    added_records = [
        {'id': s['id'], 'source': s['source'], 'split': 'test',
         'images': [{'image': path, 'sha256': image_hash(QA, Path(path))} for path in s['images']]}
        for s in qa if s['id'] in picked]
    partition = {
        'seed': SEED, 'source_quotas': quota, 'original_data_sha256': fingerprint(full),
        'original_calibration_sha256': original_manifest['calibration_sha256'],
        'holdout_sha256': holdout_sha256, 'added_calibration': added_records,
        'removed_from_eval': [s['id'] for s in qa if s['id'] not in holdout_ids],
        'holdout_counts': dict(Counter(key(s['task'], domain(s['source'])) for s in holdout_samples)),
        'holdout_qa_by_source': dict(Counter(s['source'] for s in holdout_qa)),
    }
    bundle = output / 'data'
    if bundle.exists():
        if read_json(bundle / 'partition.json') != partition:
            raise ValueError('The input data or partition changed; use a new output root')
        return partition

    with TemporaryDirectory(dir=output, prefix='.qa-split-') as tmp:
        stage = Path(tmp) / 'data'
        cal, holdout = stage / 'calibration', stage / 'holdout'
        (cal / QA).mkdir(parents=True)
        (holdout / QA).mkdir(parents=True)
        for task in ('detection', 'classification'):
            (cal / task).symlink_to(DEFAULT_CALIBRATION / task, target_is_directory=True)
            (holdout / task).symlink_to(DATA_ROOT / task, target_is_directory=True)
        shutil.copyfile(DATA_ROOT / 'dataset_categories.json', holdout / 'dataset_categories.json')
        shutil.copyfile(DATA_ROOT / QA / 'sources.json', holdout / QA / 'sources.json')
        keep_rows, add_rows = [], []
        for row in read_jsonl(DATA_ROOT / QA / ROWS):
            paths = image_paths(row)
            sample_id = QA + ':' + paths[0].as_posix()
            if sample_id in picked:
                destination = cal
                add_rows.append({**row, 'task': QA})
            elif sample_id in holdout_ids:
                destination = holdout
                keep_rows.append(row)
            else:
                continue
            for path in paths:
                link_image(image_path(DATA_ROOT, QA, path), destination / QA / path)
        if len(add_rows) != COUNT or len(keep_rows) != len(holdout_qa):
            raise ValueError('The split does not match the QA JSONL')
        write_rows(holdout / QA / ROWS, keep_rows)
        write_rows(holdout / QA / 'annotations.jsonl', (s['annotation'] for s in holdout_qa))
        random.Random(SEED).shuffle(add_rows)
        rows = [row for i, qa_row in enumerate(add_rows)
                for row in (*original_rows[2*i:2*i+2], qa_row)]
        records_by_id = {r['id']: r for r in added_records}
        added_in_order = [records_by_id[QA + ':' + image_paths(row)[0].as_posix()] for row in add_rows]
        write_rows(cal / 'calibration.jsonl', rows)
        write_json(cal / 'manifest.json', {
            'recipe': 'data5-train512-qa-test256-v1', 'split': SPLIT, 'seed': SEED, 'samples': len(rows),
            'tasks': dict(Counter(r['task'] for r in rows)), 'holdout_sha256': holdout_sha256,
            'calibration_sha256': file_hash(cal / 'calibration.jsonl'),
            'original_calibration_sha256': original_manifest['calibration_sha256'],
            'records': [r for i, qa_record in enumerate(added_in_order)
                for r in (*original_manifest['records'][2*i:2*i+2], qa_record)],
        })
        write_json(stage / 'partition.json', partition)
        stage.rename(bundle)
    return partition


def qa_subset(records, size):
    groups = defaultdict(list)
    for record in records:
        groups[record['source']].append(record['id'])
    quotas = proportional_quotas({source: len(ids) for source, ids in groups.items()}, size)
    rng = random.Random(SEED)
    picked = {sample_id for source, quota in quotas.items()
              for sample_id in rng.sample(sorted(groups[source]), quota)}
    if len(picked) != size:
        raise ValueError('Duplicate sample IDs in the parent calibration partition')
    return picked, quotas


def prepare_subset(output, parent_cal, parent_manifest, partition):
    parent_rows = list(read_jsonl(parent_cal / 'calibration.jsonl'))
    parent_records = parent_manifest['records']
    added = partition['added_calibration']
    picked, quotas = qa_subset(added, SUBSET_COUNT)
    if (len(parent_rows) != COUNT * 3 or len(parent_records) != len(parent_rows)
            or len(added) != COUNT or parent_manifest['split'] != SPLIT):
        raise ValueError('The 128-row experiment requires the complete 256-row parent calibration')
    entries = [(r, m) for r, m in zip(parent_rows, parent_records)
               if r['task'] != QA or m['id'] in picked]
    tasks = dict(Counter(row['task'] for row, _ in entries))
    if tasks != {'detection': COUNT, 'classification': COUNT, QA: SUBSET_COUNT}:
        raise ValueError(f'Unexpected subset calibration counts: {tasks}')
    subset = output / 'calibration'
    metadata = {
        'recipe': 'data5-train512-qa-test128-v1', 'split': SPLIT, 'seed': SEED,
        'samples': len(entries), 'tasks': tasks, 'records': [m for _, m in entries],
        'source_quotas': quotas, 'holdout_sha256': partition['holdout_sha256'],
        'parent_calibration_sha256': parent_manifest['calibration_sha256'],
        'original_calibration_sha256': parent_manifest['original_calibration_sha256'],
    }
    if subset.exists():
        expected = {**metadata, 'calibration_sha256': file_hash(subset / 'calibration.jsonl')}
        if (read_json(subset / 'manifest.json') != expected
                or list(read_jsonl(subset / 'calibration.jsonl')) != [r for r, _ in entries]):
            raise ValueError('The staged 128-row calibration does not match the parent partition')
        return subset, expected
    with TemporaryDirectory(dir=output, prefix='.qa128-') as tmp:
        stage = Path(tmp) / 'calibration'
        (stage / QA).mkdir(parents=True)
        for task in ('detection', 'classification'):
            (stage / task).symlink_to((parent_cal / task).resolve(), target_is_directory=True)
        for row, record in entries:
            if row['task'] != QA:
                continue
            for item in record['images']:
                path = Path(item['image'])
                src = image_path(parent_cal, QA, path)
                if file_hash(src) != item['sha256']:
                    raise ValueError(f'Calibration image no longer matches its manifest: {src}')
                link_image(src, stage / QA / path)
        write_rows(stage / 'calibration.jsonl', (r for r, _ in entries))
        metadata['calibration_sha256'] = file_hash(stage / 'calibration.jsonl')
        write_json(stage / 'manifest.json', metadata)
        stage.rename(subset)
    return subset, metadata


def compare(suite, prepare_only):
    parent_data = OUTPUT / 'data'
    partition = read_json(parent_data / 'partition.json')
    holdout_hash = partition['holdout_sha256']
    samples = load_samples(PROJECT, **selection(0))
    evaluation_hash = fingerprint(samples)
    counts = Counter(key(s['task'], domain(s['source'])) for s in samples)
    qa_count = sum(count for name, count in counts.items() if name.startswith(QA + '/'))
    if evaluation_hash != partition['original_data_sha256'] or qa_count != 2675:
        raise ValueError('Expected the complete original Data5 test selection with 2,675 QA rows')
    parent_cal = parent_data / 'calibration'
    parent_manifest = read_json(parent_cal / 'manifest.json')
    if (parent_manifest['holdout_sha256'] != holdout_hash
            or file_hash(parent_cal / 'calibration.jsonl') != parent_manifest['calibration_sha256']):
        raise ValueError('Parent calibration differs from its manifest')
    suite.calibration, subset = prepare_subset(suite.output, parent_cal, parent_manifest, partition)
    suite.calibration_sha256 = subset['calibration_sha256']
    suite.data_ids = {0: evaluation_hash}
    suite.counts = {0: counts}
    suite.log(f'128 added QA rows by source: {subset["source_quotas"]}; '
              f'full test: {qa_count} QA rows, including calibration rows')
    if prepare_only:
        return

    suite.adapter_sha256 = adapter_hashes(ADAPTER)
    parent = Suite(OUTPUT)
    parent.calibration = parent_cal
    parent.calibration_sha256 = parent_manifest['calibration_sha256']
    parent.adapter_sha256 = suite.adapter_sha256
    suite.log('Waiting for the running 256-row quantization to release the GPU')
    with (OUTPUT / 'suite.lock').open('a') as parent_lock, (DEFAULT_OUTPUT / 'suite.lock').open('a') as gpu_lock:
        fcntl.flock(parent_lock, fcntl.LOCK_EX)
        fcntl.flock(gpu_lock, fcntl.LOCK_EX)
        model256 = OUTPUT / 'model'
        report256 = parent.quantize('qa256.quantize', 'awq_gptq', 'mixed', COUNT * 3, model256,
                                    holdout_sha256=holdout_hash)
        model128 = suite.output / 'model'
        report128 = suite.quantize('qa128.quantize', 'awq_gptq', 'mixed', subset['samples'], model128,
                                   holdout_sha256=holdout_hash)
        results = {}
        for tag, model, report in (('qa256', model256, report256), ('qa128', model128, report128)):
            scores = suite.evaluate(tag + '.eval', model / 'base', model / 'adapter',
                                    suite.output / 'eval_full' / tag)
            results[tag] = {**scores, 'weight_bytes': report['quantized_weight_bytes']}
    for tag, name, weight_key in (('bf16', 'bf16', 'original_weight_bytes'),
                                  ('train512', 'awq_gptq_mixed', 'quantized_weight_bytes')):
        path = DEFAULT_OUTPUT / 'eval' / name / DATA_ROOT.name / 'metrics.json'
        if path.exists():
            metrics = read_json(path)
            if (metrics['selected_data_sha256'] != evaluation_hash
                    or metrics['selected_samples'] != len(samples)
                    or metrics['prediction_records'] != len(samples)):
                raise ValueError(f'Baseline does not match the full test set: {path}')
            results[tag] = {**metrics['primary_metrics'], 'weight_bytes': report256[weight_key]}
    if 'bf16' not in results:
        with (DEFAULT_OUTPUT / 'suite.lock').open('a') as gpu_lock:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX)
            bf16 = suite.evaluate('bf16.eval', Path(report256['source']), ADAPTER,
                                  suite.output / 'eval_full/bf16')
            results['bf16'] = {**bf16, 'weight_bytes': report256['original_weight_bytes']}
    suite.summarize(results)
    protocol = {
        'split': 'test', 'selected_data_sha256': evaluation_hash, 'qa_samples': qa_count,
        'includes_qa_calibration_rows': True,
        'qa_calibration_overlap_rows': {'qa128': SUBSET_COUNT, 'qa256': COUNT},
    }
    comparison_json = suite.output / 'comparison.json'
    write_json(comparison_json, {**read_json(comparison_json), 'evaluation_protocol': protocol})
    comparison_md = suite.output / 'comparison.md'
    heading, body = comparison_md.read_text(encoding='utf-8').split('\n', 1)
    note = ('Full Data5 test set, including all 2,675 QA rows. The QA128 and QA256 scores include '
            'their respective calibration rows and are not independent holdout scores.')
    write_text(comparison_md, f'{heading}\n\n{note}\n{body}')
    suite.log(f'Finished full-test comparison: {comparison_md}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--compare', action='store_true',
                        help='Run the 128-row subset and evaluate both variants on the full Data5 test set')
    args = parser.parse_args()
    output = (args.output_root or (COMPARE_OUTPUT if args.compare else OUTPUT)).resolve()
    if output == DEFAULT_OUTPUT or (args.compare and output == OUTPUT):
        parser.error('The experiment needs a separate output directory')
    output.mkdir(parents=True, exist_ok=True)
    suite = Suite(output)
    with (output / 'suite.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.compare:
            compare(suite, args.prepare_only)
            return
        full = load_samples(PROJECT, **selection(0))
        partition = prepare(output, full)
        selected = load_samples(PROJECT, **{**selection(0), 'data_root': output / 'data/holdout'})
        holdout_sha256 = partition['holdout_sha256']
        if fingerprint(selected) != holdout_sha256:
            raise ValueError('Staged evaluation data does not match the holdout manifest')
        suite.calibration = output / 'data/calibration'
        manifest = read_json(suite.calibration / 'manifest.json')
        suite.calibration_sha256 = manifest['calibration_sha256']
        if (manifest['holdout_sha256'] != holdout_sha256
                or file_hash(suite.calibration / 'calibration.jsonl') != suite.calibration_sha256):
            raise ValueError('Staged calibration does not match its manifest')
        suite.log(f'Calibration quotas: {partition["source_quotas"]}; holdout counts: {partition["holdout_counts"]}')
        if args.prepare_only:
            return
        suite.adapter_sha256 = adapter_hashes(ADAPTER)
        with (DEFAULT_OUTPUT / 'suite.lock').open('a') as gpu_lock:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            model = output / 'model'
            report = suite.quantize('qa256.quantize', 'awq_gptq', 'mixed', COUNT * 3, model,
                                    holdout_sha256=holdout_sha256)
        suite.log(f'Quantization complete ({report["reduction_percent"]:.2f}% reduction): {model}')


if __name__ == '__main__':
    main()

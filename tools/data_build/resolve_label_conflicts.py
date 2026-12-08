"""Remove SAFIRE duplicate images with contradictory scenario labels from a prior build."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import random
import shutil
from build_datasets import PROJECT, rows, dump, digest_file


def resolve(root):
    report_path = root/'outputs/build_report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if report.get('classification_conflicts_resolved'):
        print('Classification conflicts already resolved')
        return
    # Labels come from metadata, not directory-name guesses.
    source = Path(report['source_root'])/'SAFIRE_83K/extracted/train/metadata.jsonl'
    labels = {'SAFIRE_83K/'+r['file_name']: r['scenario'] for r in rows(source)}
    conflicts = defaultdict(set)
    duplicate_groups = defaultdict(list)
    for entry in report['excluded']:
        if entry['key'] in labels and entry['reason'].startswith('duplicate_image_of:'):
            kept = entry['reason'].split(':', 1)[1]
            if kept not in labels:
                continue
            duplicate_groups[kept].append(entry)
            if labels[kept] != labels[entry['key']]:
                conflicts[kept].update([labels[kept], labels[entry['key']]])
    manifest = list(rows(root/'outputs/manifest.jsonl'))
    removed = [item for item in manifest if item['source_key'] in conflicts]
    removed_images = {item['image'] for item in removed}
    evidence = [{'kept_source_key': key, 'labels': sorted(value),
                 'duplicate_records': [x['key'] for x in duplicate_groups[key]]}
                for key, value in sorted(conflicts.items())]
    dump(root/'outputs/classification_conflicts.json', evidence)
    original_manifest = root/'outputs/manifest_before_conflicts.jsonl'
    shutil.copy2(root/'outputs/manifest.jsonl', original_manifest)
    validation_path = root/'outputs/validation_report.json'
    if validation_path.exists():
        validation = json.loads(validation_path.read_text(encoding='utf-8'))
        validation['passed'] = False
        validation['errors'] = ['Conflicting classification labels removed; run validation again']
        dump(validation_path, validation)
    base = root/'data/classification'
    for split in ('train', 'val', 'test'):
        path = base/f'{split}_qwen.jsonl'
        temp = path.with_suffix('.jsonl.conflict-tmp')
        with temp.open('w', encoding='utf-8') as handle:
            for row in rows(path):
                if row['image'] not in removed_images:
                    handle.write(json.dumps(row, ensure_ascii=False)+'\n')
        temp.replace(path)
    for item in removed:
        # Only remove generated output entries, never the source image.
        image_path = (base/item['image']).resolve()
        image_path.relative_to((base/'images').resolve())
        label_path = (base/'labels'/Path(item['image']).relative_to('images')).with_suffix('.txt').resolve()
        label_path.relative_to((base/'labels').resolve())
        image_path.unlink()
        label_path.unlink()
        stat = report['statistics']['classification/'+item['split']+'/'+item['source']]
        stat['images'] -= 1
        stat['classes'][labels[item['source_key']]] -= 1
        report['excluded'].append({'key': item['source_key'], 'split': item['split'],
                                   'reason': 'conflicting_classification_labels'})
    for kept in conflicts:
        for entry in duplicate_groups[kept]:
            entry['reason'] = 'conflicting_classification_labels'
    with (root/'outputs/manifest.jsonl').open('w', encoding='utf-8') as handle:
        for item in manifest:
            if not (item['task'] == 'classification' and item['image'] in removed_images):
                handle.write(json.dumps(item, ensure_ascii=False)+'\n')
    report['accepted_images'] -= len(removed)
    report['excluded_images'] = len(report['excluded'])
    report['classification_conflicts_resolved'] = True
    report['conflicting_unique_images_removed'] = len(removed)
    dump(report_path, report)
    print(f'Removed {len(removed)} unique images with conflicting classification labels')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=PROJECT)
    resolve(parser.parse_args().root.resolve())

# Data preparation utilities are grouped in tools/data_build.

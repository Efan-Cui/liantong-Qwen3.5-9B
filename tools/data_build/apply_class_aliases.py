"""Apply configured detection class aliases to an existing completed build.

Images/splits stay fixed; TXT IDs, SFT answers and statistics change.
Run validate_dataset.py afterwards; any existing validation result is invalidated.
"""
from collections import Counter
import argparse
import json
from pathlib import Path
from build_datasets import PROJECT, dump, rows
from prepare_qwen3vl_sft import load_classes


def apply(root):
    config = json.loads((root/'configs/datasets.json').read_text(encoding='utf-8'))
    aliases = config.get('detection_label_aliases', {})
    base = root/'data/detection'
    old = load_classes(base/'classes.txt')
    new = sorted({aliases.get(label, label) for label in old})
    remap = {i: new.index(aliases.get(label, label)) for i, label in enumerate(old)}
    if old == new and all(old[i] == aliases.get(old[i],old[i]) for i in range(len(old))):
        print('Class aliases already applied')
        return
    report_path = root/'outputs/validation_report.json'
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding='utf-8'))
        dump(root/'outputs/validation_before_aliases.json', report)
        report['passed'] = False
        report['errors'] = ['Class aliases changed; run validate_dataset.py again']
        dump(report_path, report)
    # Stage all changed labels before replacing any originals.
    staged = []
    for label_path in sorted((base/'labels').rglob('*.txt')):
        converted = []
        for line in label_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                parts = line.split()
                converted.append(str(remap[int(parts[0])])+' '+' '.join(parts[1:]))
        temp = label_path.with_suffix('.txt.alias-tmp')
        temp.write_text('\n'.join(converted)+'\n' if converted else '', encoding='utf-8')
        staged.append((temp, label_path))
    for split in ('train', 'val', 'test'):
        path = base/f'{split}_qwen.jsonl'
        temp = path.with_suffix('.jsonl.alias-tmp')
        with temp.open('w', encoding='utf-8') as handle:
            for row in rows(path):
                answer = json.loads(row['conversations'][1]['value'])
                for obj in answer:
                    obj['label'] = aliases.get(obj['label'], obj['label'])
                row['conversations'][1]['value'] = json.dumps(answer, ensure_ascii=False, separators=(',', ':'))
                handle.write(json.dumps(row, ensure_ascii=False)+'\n')
        staged.append((temp, path))
    for temp, path in staged:
        temp.replace(path)
    (base/'classes.txt').write_text('\n'.join(new)+'\n', encoding='utf-8')
    report_path = root/'outputs/build_report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    report['config'] = config
    report['classes']['detection'] = new
    for key, stat in report['statistics'].items():
        if key.startswith('detection/'):
            counts = Counter()
            for label, count in stat['classes'].items():
                counts[aliases.get(label, label)] += count
            stat['classes'] = dict(counts)
    dump(report_path, report)
    print(f'Applied detection aliases: {len(old)} -> {len(new)} classes; revalidation required')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=PROJECT)
    apply(parser.parse_args().root)

# Data preparation utilities are grouped in tools/data_build.

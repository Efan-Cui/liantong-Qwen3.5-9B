"""Apply the second requested category cleanup in place after preflight validation."""
from pathlib import Path
from collections import Counter
import json
import re

ROOT = Path(__file__).resolve().parents[1]
DATA = (ROOT / 'data_new').resolve()
STAGE = ROOT / '.data_new_stage2'
REMOVE = {
    'classification': set('Aerospace_Operation Barbecue Gas_Stove Incense Volcano'.split()),
    'detection': set('Cottontail-Rabbit diningtable fish'.split()),
}
PATTERN = re.compile(r'(categories:\n)(\[[^\n]*\])')


def main():
    assert DATA.is_dir() and not STAGE.exists()
    STAGE.mkdir()
    plans = {}
    report = {}
    for task, banned in REMOVE.items():
        folder = DATA / task
        stage = STAGE / task
        stage.mkdir()
        classes = (folder / 'classes.txt').read_text(encoding='utf-8').splitlines()
        assert banned <= set(classes)
        rename = {'human': 'person'} if task == 'detection' else {}
        new_classes = [c for c in classes if c not in banned and c not in rename]
        mapping = {i: new_classes.index(rename.get(c, c)) for i, c in enumerate(classes) if c not in banned}
        class_bytes = (folder / 'classes.txt').read_bytes()
        (stage / 'classes.txt').write_bytes(b''.join(line for line in class_bytes.splitlines(keepends=True) if line.decode('utf-8').strip() not in banned | set(rename)))
        before_images = set()
        kept = {}
        files = {}
        for source in sorted(folder.glob('*.jsonl')):
            stats = Counter()
            with source.open('rb') as inp, (stage / source.name).open('wb') as out:
                for raw in inp:
                    if not raw.strip():
                        out.write(raw)
                        continue
                    row = json.loads(raw)
                    before_images.add(row['image'])
                    stats['before'] += 1
                    answer = next(c for c in row['conversations'] if c['from'] == 'gpt')
                    objects = json.loads(answer['value'])
                    if task == 'classification':
                        if objects['label'] in banned:
                            continue
                        names = [objects['label']]
                    else:
                        stats['removed_boxes'] += sum(o['label'] in banned for o in objects)
                        remaining = [dict(o, label=rename.get(o['label'], o['label'])) for o in objects if o['label'] not in banned]
                        if not remaining:
                            continue
                        stats['renamed_boxes'] += sum(o['label'] in rename for o in objects)
                        if remaining != objects:
                            answer['value'] = json.dumps(remaining, ensure_ascii=False, separators=(',', ':'))
                        names = [o['label'] for o in remaining]
                    for c in row['conversations']:
                        if c['from'] != 'human':
                            continue
                        def replace(match):
                            old = json.loads(match[2])
                            new = list(dict.fromkeys(rename.get(n, n) for n in old if n not in banned))
                            assert new and set(names) <= set(new)
                            return match[0] if new == old else match[1] + json.dumps(new, ensure_ascii=False)
                        c['value'], count = PATTERN.subn(replace, c['value'])
                        assert count == 1
                    expected = Counter(names)
                    assert row['image'] not in kept or kept[row['image']] == expected
                    kept[row['image']] = expected
                    stats['after'] += 1
                    if row == json.loads(raw):
                        out.write(raw)
                    else:
                        ending = b'\r\n' if raw.endswith(b'\r\n') else b'\n' if raw.endswith(b'\n') else b''
                        out.write(json.dumps(row, ensure_ascii=False).encode('utf-8') + ending)
            files[source.name] = dict(stats)
        images = {p.relative_to(folder).as_posix() for p in (folder / 'images').rglob('*') if p.is_file()}
        assert images == before_images
        changes = []
        deletions = []
        expected_label_paths = set()
        for image in sorted(before_images):
            relative = Path(image)
            assert relative.parts[0] == 'images' and '..' not in relative.parts
            label = Path('labels', *relative.parts[1:]).with_suffix('.txt')
            expected_label_paths.add(label.as_posix())
            label_path = folder / label
            raw = label_path.read_bytes()
            output = []
            observed = Counter()
            for line in raw.decode('utf-8').splitlines(keepends=True):
                if not line.strip():
                    output.append(line)
                    continue
                match = re.fullmatch(r'(\s*)(\d+)(.*)', line, re.DOTALL)
                assert match
                old_id = int(match[2])
                assert 0 <= old_id < len(classes)
                if old_id in mapping:
                    observed[new_classes[mapping[old_id]]] += 1
                    output.append(match[1] + str(mapping[old_id]) + match[3])
            if image not in kept:
                assert not observed, (image, observed)
                deletions.extend([folder / image, label_path])
            else:
                assert observed == kept[image], (image, observed, kept[image])
                updated = ''.join(output).encode('utf-8')
                if updated != raw:
                    changes.append((label_path, updated))
        actual_labels = {p.relative_to(folder).as_posix() for p in (folder / 'labels').rglob('*') if p.is_file()}
        assert actual_labels == expected_label_paths
        plans[task] = (kept, new_classes, changes, deletions)
        report[task] = {'removed_classes': sorted(banned), 'renamed_classes': rename, 'classes_before': len(classes), 'classes_after': len(new_classes), 'images_before': len(before_images), 'images_after': len(kept), 'images_removed': len(before_images)-len(kept), 'files': files}
        print(task, 'PREFLIGHT PASSED', json.dumps(report[task]), flush=True)

    # All paths and mappings have passed checks before modifying data_new.
    for task, (kept, new_classes, changes, deletions) in plans.items():
        folder = DATA / task
        for path, content in changes:
            assert path.resolve().is_relative_to(DATA)
            path.write_bytes(content)
        for path in deletions:
            assert path.resolve().is_relative_to(DATA)
            path.unlink()
        for staged in (STAGE / task).iterdir():
            staged.replace(folder / staged.name)
        (STAGE / task).rmdir()
        assert (folder / 'classes.txt').read_text(encoding='utf-8').splitlines() == new_classes
        images = {p.relative_to(folder).as_posix() for p in (folder / 'images').rglob('*') if p.is_file()}
        assert images == set(kept)
        assert sum(p.is_file() for p in (folder / 'labels').rglob('*')) == len(kept)
        for image, expected in kept.items():
            rel = Path(image)
            label = folder / Path('labels', *rel.parts[1:]).with_suffix('.txt')
            actual = Counter(new_classes[int(line.split()[0])] for line in label.read_text(encoding='utf-8').splitlines() if line.strip())
            assert actual == expected
        for file in folder.glob('*.jsonl'):
            for line in file.open(encoding='utf-8'):
                if not line.strip():
                    continue
                row = json.loads(line)
                assert row['image'] in images
                for c in row['conversations']:
                    if c['from'] == 'human':
                        names = json.loads(PATTERN.search(c['value'])[2])
                        assert len(names) == len(set(names)) and set(names) <= set(new_classes)
                    elif c['from'] == 'gpt':
                        answer = json.loads(c['value'])
                        names = [answer['label']] if task == 'classification' else [o['label'] for o in answer]
                        assert Counter(names) == kept[row['image']]
        print(task, 'POST-WRITE VALIDATION PASSED', flush=True)
    STAGE.rmdir()
    (ROOT / 'data_new_processing_report_stage2.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('ALL VALIDATIONS PASSED', flush=True)


if __name__ == '__main__':
    main()

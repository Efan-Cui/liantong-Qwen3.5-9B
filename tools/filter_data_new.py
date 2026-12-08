"""Build data_new without modifying data; validate images, prompts and labels."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data'
TARGET = ROOT / 'data_new'
REMOVED = {
    'classification': set('Sky_Lantern_Hot_Balloon Forest_Scene Meteor Open_Grassland'.split()),
    'detection': set('Crab Lobster Shrimp chanterelle dock tvmonitor stingray starfish shark sofa raccoon puffin pottedplant pistol pothole penguin lift jetski jellyfish'.split()),
}
PATTERN = re.compile(r'(categories:\n)(\[[^\n]*\])')


def transform(row, task):
    banned = REMOVED[task]
    answer = next(c for c in row['conversations'] if c['from'] == 'gpt')
    original = json.loads(answer['value'])
    if task == 'classification':
        if original['label'] in banned:
            return None
    else:
        kept = [obj for obj in original if obj['label'] not in banned]
        if not kept:
            return None
        if kept != original:
            answer['value'] = json.dumps(kept, ensure_ascii=False, separators=(',', ':'))
    for conversation in row['conversations']:
        if conversation['from'] == 'human':
            def replace(match):
                categories = json.loads(match[2])
                remaining = [c for c in categories if c not in banned]
                assert remaining
                return match[0] if remaining == categories else match[1] + json.dumps(remaining, ensure_ascii=False)
            conversation['value'], count = PATTERN.subn(replace, conversation['value'])
            assert count == 1
    return row


def main():
    if TARGET.exists():
        raise RuntimeError(f'Refusing to overwrite {TARGET}')
    TARGET.mkdir()
    report = {}
    for task, banned in REMOVED.items():
        src, dst = SOURCE / task, TARGET / task
        dst.mkdir()
        classes = (src / 'classes.txt').read_text(encoding='utf-8').splitlines()
        assert banned <= set(classes)
        remaining = [c for c in classes if c not in banned]
        mapping = {i: remaining.index(c) for i, c in enumerate(classes) if c not in banned}
        original_classes = (src / 'classes.txt').read_bytes().decode('utf-8')
        (dst / 'classes.txt').write_bytes(''.join(line for line in original_classes.splitlines(keepends=True) if line.strip() not in banned).encode('utf-8'))
        kept_images = {}
        details = {}
        for source_jsonl in sorted(src.glob('*.jsonl')):
            before = after = removed_boxes = 0
            with source_jsonl.open('rb') as inp, (dst / source_jsonl.name).open('wb') as out:
                for raw in inp:
                    if not raw.strip():
                        out.write(raw)
                        continue
                    before += 1
                    row = json.loads(raw)
                    original_answer = json.loads(next(c['value'] for c in row['conversations'] if c['from'] == 'gpt'))
                    if task == 'detection':
                        removed_boxes += sum(obj['label'] in banned for obj in original_answer)
                    updated = transform(row, task)
                    if updated is None:
                        continue
                    after += 1
                    original_row = json.loads(raw)
                    if updated == original_row:
                        out.write(raw)
                    else:
                        ending = b'\r\n' if raw.endswith(b'\r\n') else b'\n' if raw.endswith(b'\n') else b''
                        out.write(json.dumps(updated, ensure_ascii=False).encode('utf-8') + ending)
                    answer = json.loads(next(c['value'] for c in updated['conversations'] if c['from'] == 'gpt'))
                    names = [answer['label']] if task == 'classification' else [obj['label'] for obj in answer]
                    expected = Counter(names)
                    image = updated['image']
                    assert image not in kept_images or kept_images[image] == expected
                    kept_images[image] = expected
            details[source_jsonl.name] = {'before': before, 'after': after, 'removed': before-after, 'removed_boxes': removed_boxes}
        print(task, 'JSONL complete', json.dumps(details), flush=True)
        jobs = []
        for image, expected in kept_images.items():
            relative = Path(image)
            assert relative.parts[0] == 'images' and '..' not in relative.parts
            label = Path('labels', *relative.parts[1:]).with_suffix('.txt')
            jobs.append((relative, label, expected))
        directories = {dst / rel.parent for image, label, _ in jobs for rel in (image, label)}
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

        def copy_and_validate(job):
            image, label, expected = job
            raw_label = (src / label).read_bytes().decode('utf-8')
            lines = []
            observed = Counter()
            for line in raw_label.splitlines(keepends=True):
                if not line.strip():
                    lines.append(line)
                    continue
                match = re.match(r'(\s*)(\d+)(.*)', line, re.DOTALL)
                assert match, (label, line)
                old_id = int(match[2])
                assert 0 <= old_id < len(classes), (label, old_id)
                if old_id in mapping:
                    observed[classes[old_id]] += 1
                    lines.append(match[1] + str(mapping[old_id]) + match[3])
            assert observed == expected, (label, observed, expected)
            (dst / label).write_bytes(''.join(lines).encode('utf-8'))
            shutil.copy2(src / image, dst / image)
            # Byte-level verification ensures copied images are unchanged.
            assert hashlib.sha256((src / image).read_bytes()).digest() == hashlib.sha256((dst / image).read_bytes()).digest(), image
            actual = Counter(remaining[int(line.split()[0])] for line in (dst / label).read_text(encoding='utf-8').splitlines() if line.strip())
            assert actual == expected

        with ThreadPoolExecutor(max_workers=8) as pool:
            for n, _ in enumerate(pool.map(copy_and_validate, jobs), 1):
                if n % 10000 == 0:
                    print(task, 'copied and verified', n, '/', len(jobs), flush=True)
        # Independently walk output records against the source in the same order.
        for file in src.glob('*.jsonl'):
            with file.open(encoding='utf-8') as original, (dst / file.name).open(encoding='utf-8') as output:
                output_rows = (json.loads(line) for line in output if line.strip())
                for line in original:
                    if not line.strip():
                        continue
                    expected_row = transform(json.loads(line), task)
                    if expected_row is None:
                        continue
                    actual_row = next(output_rows)
                    assert actual_row == expected_row
                    assert (dst / actual_row['image']).is_file()
                    for c in actual_row['conversations']:
                        if c['from'] == 'human':
                            names = json.loads(PATTERN.search(c['value'])[2])
                            assert not banned.intersection(names)
                assert next(output_rows, None) is None
        actual_images = {p.relative_to(dst).as_posix() for p in (dst / 'images').rglob('*') if p.is_file()}
        assert actual_images == set(kept_images)
        assert sum(p.is_file() for p in (dst / 'labels').rglob('*')) == len(kept_images)
        report[task] = {'removed_classes': sorted(banned), 'classes_before': len(classes), 'classes_after': len(remaining), 'images_after': len(kept_images), 'files': details}
        print(task, 'VALIDATED', len(kept_images), 'images;', len(remaining), 'classes', flush=True)
    (ROOT / 'data_new_processing_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('ALL VALIDATIONS PASSED', flush=True)


if __name__ == '__main__':
    main()

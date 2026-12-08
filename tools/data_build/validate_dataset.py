"""CPU-only validation of paths, labels, protocol, hashes and split isolation."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageOps
from prepare_qwen3vl_sft import (
    DET_PROMPT, CLS_PROMPT, load_classes, parse_detection_label, parse_classification_label,
)
from build_datasets import PROJECT, rows, dump, safe_path, digest_file
from prompt_variants import category_prompt


def check(root, rehash=False, decode=False, visual_count=100):
    category_ranges = json.loads((root/'configs/dataset_categories.json').read_text(encoding='utf-8'))
    errors = []
    totals = Counter()
    hashes = {}
    groups = {}
    expected = {}
    for item in rows(root/'outputs/manifest.jsonl'):
        key = (item['task'], item['split'], item['image'])
        if key in expected:
            errors.append(f'Duplicate manifest entry: {key}')
        expected[key] = item
        if item['sha256'] in hashes:
            errors.append(f'Duplicate content: {key} vs {hashes[item["sha256"]]}')
        hashes[item['sha256']] = key
        if item['group']:
            old = groups.setdefault(item['group'], item['split'])
            if old != item['split']:
                errors.append(f'Original-image group leakage: {item["group"]}')
    candidates = []
    visited = set()
    for task in ('detection', 'classification'):
        base = root/'data'/task
        classes = load_classes(base/'classes.txt')
        train_records = {}
        for split in ('train', 'val', 'test'):
            path = base/f'{split}_qwen.jsonl'
            for line_number, record in enumerate(rows(path), 1):
                if line_number % 5000 == 0:
                    print(f'Checking {task}/{split}: {line_number}', flush=True)
                try:
                    relative = record['image']
                    key = (task, split, relative)
                    if key not in expected or key in visited:
                        raise ValueError('Missing manifest or duplicate record')
                    visited.add(key)
                    image_path = safe_path(base, relative)
                    if not relative.startswith(f'images/{split}/'):
                        raise ValueError('Invalid image path prefix')
                    if not image_path.is_file():
                        raise ValueError('Image missing')
                    if rehash and digest_file(image_path) != expected[key]['sha256']:
                        raise ValueError('Image hash mismatch')
                    if decode:
                        with Image.open(image_path) as im:
                            im.load()
                    label_path = base/'labels'/Path(relative).relative_to('images')
                    label_path = label_path.with_suffix('.txt')
                    conv = record['conversations']
                    if len(conv) != 2 or conv[0]['from'] != 'human' or conv[1]['from'] != 'gpt':
                        raise ValueError('Invalid conversation roles')
                    source = '/'.join(Path(relative).parts[2:-1])
                    expected_prompt = category_prompt(task, category_ranges[task][source], source)
                    if conv[0]['value'] not in (expected_prompt, DET_PROMPT if task == 'detection' else CLS_PROMPT):
                        raise ValueError('Prompt differs from guide protocol')
                    answer = json.loads(conv[1]['value'])
                    if task == 'detection':
                        correct = parse_detection_label(label_path, classes)
                        if not isinstance(answer, list):
                            raise ValueError('Detection answer is not a list')
                        for obj in answer:
                            if set(obj) != {'label', 'bbox_2d'} or obj['label'] not in classes:
                                raise ValueError('Invalid detection fields/label')
                            box = obj['bbox_2d']
                            if len(box) != 4 or any(type(v) is not int or not 0 <= v <= 1000 for v in box):
                                raise ValueError('Invalid integer box')
                            if box[2] <= box[0] or box[3] <= box[1]:
                                raise ValueError('Degenerate box')
                        candidates.append((base, record))
                    else:
                        correct = {'label': parse_classification_label(label_path, classes)}
                    if answer != correct:
                        raise ValueError('TXT and JSONL disagree')
                    totals[task+'/'+split] += 1
                    if split == 'train':
                        train_records[relative] = record
                except (KeyError, ValueError, TypeError, OSError, SyntaxError) as exc:
                    errors.append(f'{path.name}:{line_number}:{task}: {exc}')
            print(f'Checked {task}/{split}: {totals[task+"/"+split]}', flush=True)
    if visited != expected.keys():
        errors.append(f'Manifest/SFT mismatch: {len(expected.keys()-visited)} unvisited records')
    # Sample all source datasets, then fill at random to reach >= 100 images.
    rng = random.Random(20260918)
    rng.shuffle(candidates)
    selected, remainder, covered = [], [], set()
    for entry in candidates:
        source = Path(entry[1]['image']).parts[2]
        if source not in covered:
            selected.append(entry)
            covered.add(source)
        else:
            remainder.append(entry)
    selected = (selected + remainder)[:visual_count]
    visual_dir = root/'outputs/visualizations'
    visual_dir.mkdir(parents=True, exist_ok=True)
    thumbnails = []
    entries = []
    for i, (base, record) in enumerate(selected):
        try:
            with Image.open(base/record['image']) as original:
                image = original.convert('RGB')
            image.thumbnail((1280, 960))
            width, height = image.size
            draw = ImageDraw.Draw(image)
            for obj in json.loads(record['conversations'][1]['value']):
                x1, y1, x2, y2 = obj['bbox_2d']
                box = (x1*width/1000, y1*height/1000, x2*width/1000, y2*height/1000)
                draw.rectangle(box, outline='red', width=2)
                draw.text((box[0], box[1]), obj['label'], fill='yellow', stroke_width=1, stroke_fill='black')
            filename = f'{i:03d}.jpg'
            image.save(visual_dir/filename)
            tile = ImageOps.pad(image, (256, 192), color='white')
            ImageDraw.Draw(tile).text((4, 4), filename, fill='yellow', stroke_width=1, stroke_fill='black')
            thumbnails.append(tile)
            entries.append({'visualization': filename, 'image': record['image']})
        except (OSError, ValueError) as exc:
            errors.append(f'Visualization decode error {record["image"]}: {exc}')
    for page in range((len(thumbnails)+24)//25):
        sheet = Image.new('RGB', (1280, 960), 'white')
        for index, thumbnail in enumerate(thumbnails[page*25:(page+1)*25]):
            sheet.paste(thumbnail, ((index%5)*256, (index//5)*192))
        sheet.save(visual_dir/f'contact_{page+1}.jpg')
    dump(visual_dir/'index.json', entries)
    report = {'passed': not errors, 'counts': dict(totals), 'errors': errors,
              'checked_manifest_images': len(expected), 'rehash': rehash,
              'full_image_decode': decode, 'visualized_images': len(thumbnails),
              'note': 'Smoke files are data subsets only; no model training was performed.'}
    report['manifest_sha256'] = digest_file(root/'outputs/manifest.jsonl')
    report['decoded_this_run'] = decode
    build_report = json.loads((root/'outputs/build_report.json').read_text(encoding='utf-8'))
    evidence = build_report.get('image_integrity', {})
    if (rehash and not decode and evidence.get('all_accepted_images_decoded')
            and evidence.get('manifest_sha256') == report['manifest_sha256']):
        report['full_image_decode'] = True
        report['image_decode_evidence'] = 'Build decoded new content, reused verified prior content; current manifest and all image SHA256 rechecked'
    previous_path = root/'outputs/validation_before_aliases.json'
    if rehash and not decode and previous_path.exists():
        previous = json.loads(previous_path.read_text(encoding='utf-8'))
        if (previous.get('passed') and previous.get('full_image_decode')
                and previous.get('manifest_sha256') == report['manifest_sha256']):
            report['full_image_decode'] = True
            report['image_decode_evidence'] = 'validation_before_aliases.json; unchanged manifest and all image hashes rechecked'
        elif previous.get('passed') and previous.get('full_image_decode'):
            original_manifest = root/'outputs/manifest_before_conflicts.jsonl'
            if original_manifest.exists() and digest_file(original_manifest) == previous.get('manifest_sha256'):
                old_hashes = {r['sha256'] for r in rows(original_manifest)}
                if set(hashes).issubset(old_hashes):
                    report['full_image_decode'] = True
                    report['image_decode_evidence'] = 'Previously decoded corpus subset; original manifest fingerprint verified; all remaining image hashes rechecked'
    if (root/'configs/dataset_categories.json').exists():
        from prompt_variants import validate
        variant_report = validate(root)
        report['category_prompt_variant_passed'] = variant_report['passed']
        report['errors'].extend(variant_report['errors'])
        report['passed'] = not report['errors']
    dump(root/'outputs/validation_report.json', report)
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return not errors


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=PROJECT)
    p.add_argument('--rehash', action='store_true')
    p.add_argument('--decode-images', action='store_true')
    p.add_argument('--visual-count', type=int, default=100)
    args = p.parse_args()
    raise SystemExit(0 if check(args.root.resolve(), args.rehash, args.decode_images, args.visual_count) else 1)

# Data preparation utilities are grouped in tools/data_build.

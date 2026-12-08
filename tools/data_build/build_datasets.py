"""Build portable task datasets from local ground-truth sources, without a model."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET

from PIL import Image
from prepare_qwen3vl_sft import DET_PROMPT, CLS_PROMPT, make_record, yolo_to_qwen1000

PROJECT = Path(__file__).resolve().parents[2]
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def rows(path):
    with path.open(encoding='utf-8-sig') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def safe_path(root, name):
    path = (root / str(name).replace('\\', '/')).resolve()
    path.relative_to(root.resolve())
    return path


def digest_file(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


@dataclass
class Sample:
    source: str
    task: str
    split: str
    image: Path
    key: str
    answer: object  # Detection: [(label, pixel xyxy), ...]; classification: label
    width: int = 0
    height: int = 0
    group: str = ''
    sha256: str = ''
    original_split: str = ''
    normalized: list = field(default_factory=list)
    candidates: tuple = ()


def coco(annotation, images, source, split):
    data = json.loads(annotation.read_text(encoding='utf-8'))
    if 'annotations' not in data:
        raise ValueError(f'Annotation-free COCO is not a negative dataset: {annotation}')
    categories = {c['id']: c['name'] for c in data['categories']}
    used_ids = {a['category_id'] for a in data['annotations']}
    parent_names = {c.get('supercategory') for c in data['categories']}
    candidate_names = tuple(c['name'] for c in data['categories']
                            if c['id'] in used_ids or c['name'] not in parent_names)
    grouped = defaultdict(list)
    known = {im['id'] for im in data['images']}
    if len(known) != len(data['images']):
        raise ValueError(f'Duplicate image IDs: {annotation}')
    for ann in data['annotations']:
        if ann['image_id'] not in known:
            raise ValueError(f'Orphan annotation: {annotation}')
        x, y, w, h = ann['bbox']
        # Keep crowds as boxes: never silently turn an image into a false negative.
        grouped[ann['image_id']].append((categories[ann['category_id']], [x, y, x+w, y+h]))
    for im in data['images']:
        yield Sample(source, 'detection', split, safe_path(images, im['file_name']),
                     f'{source}/{split}/{im["file_name"]}', grouped[im['id']], im['width'], im['height'],
                     candidates=candidate_names)


def voc(root, spec):
    source = spec['name']
    image_index = defaultdict(list)
    for image in sorted(root.rglob('*')):
        if image.suffix.lower() in EXTENSIONS:
            image_index[image.stem].append(image)
    splits = {}
    if spec['format'] == 'voc_split':
        for split in ('train', 'val', 'test'):
            f = root / 'VOC2028/ImageSets/Main' / f'{split}.txt'
            for key in f.read_text().split():
                if key in splits:
                    raise ValueError(f'Conflicting VOC splits: {key}')
                splits[key] = split
    for xml in sorted(root.rglob('*.xml')):
        tree = ET.parse(xml).getroot()
        matches = image_index.get(xml.stem, [])
        if len(matches) != 1:
            raise ValueError(f'Missing/ambiguous VOC image: {xml}')
        if splits and xml.stem not in splits:
            raise ValueError(f'VOC image missing split: {xml}')
        width = int(tree.findtext('size/width', '0'))
        height = int(tree.findtext('size/height', '0'))
        answer = []
        for obj in tree.findall('object'):
            label = obj.findtext('name').strip()
            label = spec.get('label_map', {}).get(label, label)
            b = obj.find('bndbox')
            box = [float(b.findtext(k)) for k in ('xmin', 'ymin', 'xmax', 'ymax')]
            # Pascal VOC 1-based inclusive -> 0-based edge coordinates.
            box[0] -= spec.get('voc_origin', 1)
            box[1] -= spec.get('voc_origin', 1)
            answer.append((label, box))
        yield Sample(source, 'detection', splits.get(xml.stem, 'auto'), matches[0],
                     f'{source}/{xml.relative_to(root).as_posix()}', answer, width, height)


def load_source(root, spec):
    source, fmt = spec['name'], spec['format']
    if fmt == 'acdc':
        for split in ('train', 'val'):
            yield from coco(root/'gt_detection'/f'instancesonly_{split}_gt_detection.json',
                            root/'rgb_anon', source, split)
    elif fmt == 'roboflow_coco':
        for folder, split in [('train', 'train'), ('valid', 'val'), ('test', 'test')]:
            yield from coco(root/folder/'_annotations.coco.json', root/folder, source, split)
    elif fmt == 'odinw_test':
        for annotation in sorted((root/'odinw_eval').glob('*/annotations.json')):
            yield from coco(annotation, annotation.parent/'images',
                            source+'/'+annotation.parent.name, 'test')
    elif fmt == 'odinw_full':
        for subset, relative in spec['subsets'].items():
            base = safe_path(root, relative)
            for split, folder in [('train', 'train'), ('val', 'valid'), ('test', 'test')]:
                if subset == 'pistols':
                    annotation = base/f'{split}_annotations_without_background.json'
                    images = base
                else:
                    images = base/folder
                    annotation = images/'annotations_without_background.json'
                # PascalVOC has train/valid, and minival is only a subset of valid.
                if not annotation.exists() and subset == 'PascalVOC' and split == 'test':
                    continue
                if not annotation.is_file():
                    raise FileNotFoundError(f'Missing selected ODinW split: {annotation}')
                yield from coco(annotation, images, source+'/'+subset, split)
    elif fmt in ('voc', 'voc_split'):
        yield from voc(root, spec)
    elif fmt == 'safire':
        base = root/'extracted/train'
        for row in rows(base/'metadata.jsonl'):
            yield Sample(source, 'classification', 'auto', safe_path(base, row['file_name']),
                         source+'/'+row['file_name'], row['scenario'])
    elif fmt == 'sturm':
        for split in ('train', 'val', 'test'):
            for name in (root/f'{split}.txt').read_text().splitlines():
                name = name.strip().replace('\\', '/')
                if not name:
                    continue
                # Crop/augmentation suffixes belong to the same original vehicle image.
                group = re.sub(r'-Level\d+_\d+$', '', Path(name).stem)
                yield Sample(source, 'classification', split, safe_path(root/'upscaled_images', name),
                             source+'/'+name, Path(name).parts[0], group=source+'/'+group)
    else:
        raise ValueError(f'Unsupported format: {fmt}')


def normalize(sample, issues):
    if sample.task != 'detection':
        if not isinstance(sample.answer, str) or not sample.answer.strip():
            raise ValueError('Empty classification label')
        return
    converted = []
    for label, box in sample.answer:
        if not all(math.isfinite(v) for v in box):
            raise ValueError(f'Non-finite box: {box}')
        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f'Invalid source box: {box}')
        clipped = [max(0, min(sample.width, x1)), max(0, min(sample.height, y1)),
                   max(0, min(sample.width, x2)), max(0, min(sample.height, y2))]
        if clipped != box:
            issues.append({'key': sample.key, 'action': 'clip_box', 'before': box, 'after': clipped})
        x1, y1, x2, y2 = clipped
        yolo = [(x1+x2)/2/sample.width, (y1+y2)/2/sample.height,
                (x2-x1)/sample.width, (y2-y1)/sample.height]
        bbox = yolo_to_qwen1000(*yolo)
        converted.append((label, yolo, bbox))
    sample.normalized = converted


def materialize(source, destination, mode):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if digest_file(source) != digest_file(destination):
            raise FileExistsError(f'Different image already exists: {destination}')
        return
    if mode == 'hardlink':
        try:
            os.link(source, destination)
            return
        except OSError:
            pass
    shutil.copy2(source, destination)


def build(args):
    config = json.loads(args.config.read_text(encoding='utf-8'))
    output = args.output.resolve()
    mode = args.image_mode or config['image_mode']
    # Prevent accidental mixing with old images/labels; repeat builds use a fresh output.
    for task in ('detection', 'classification'):
        if (output/'data'/task/'train_qwen.jsonl').exists():
            raise FileExistsError('Output already built; use --output with a new directory.')
    report = {'config': config, 'source_root': str(args.source.resolve()),
              'image_mode': mode, 'source_counts': {}, 'issues': [], 'quarantined': [],
              'excluded': [], 'limitations': [
                  'ODinW uses selected full train/valid/test annotations from odinw_35; legacy odinw_eval is not mixed in.',
                  'RefCOCO is excluded from this experiment.',
                  'ACDC test has no ground truth and is not converted into negative samples.',
                  'VOC uses 1-based inclusive coordinates (configurable voc_origin).',
                  'Exact byte duplicates and STURM original-image groups are checked; near duplicates are not exhaustively detected.',
                  'Model/tokenizer loading, context truncation and overfit testing require the server and have not run.'
              ]}
    samples = []
    vocabularies = {'detection': defaultdict(set), 'classification': defaultdict(set)}
    for spec in config['datasets']:
        root = args.source/spec['path']
        loaded = list(load_source(root, spec))
        aliases = config.get('detection_label_aliases', {})
        for sample in loaded:
            if sample.task == 'detection':
                sample.answer = [(aliases.get(label, label), box) for label, box in sample.answer]
                sample.candidates = tuple(aliases.get(label, label) for label in sample.candidates)
                vocabularies['detection'][sample.source].update(sample.candidates)
                vocabularies['detection'][sample.source].update(label for label, _ in sample.answer)
            else:
                vocabularies['classification'][sample.source].add(sample.answer)
        report['source_counts'][spec['name']] = len(loaded)
        print(f'Loaded {spec["name"]}: {len(loaded)}', flush=True)
        samples.extend(loaded)
    vocabularies = {task: {source: sorted(labels) for source, labels in sources.items()}
                    for task, sources in vocabularies.items()}
    dump(output/'configs/dataset_categories.json', vocabularies)
    report['dataset_categories'] = vocabularies
    # Fixed class lists include all source labels, including held-out-only classes.
    classes = {}
    for task in ('detection', 'classification'):
        labels = set()
        for source_labels in vocabularies[task].values():
            labels.update(source_labels)
        for sample in samples:
            if sample.task == task:
                labels.update([sample.answer] if task == 'classification' else [x[0] for x in sample.answer])
        classes[task] = sorted(labels)
        directory = output/'data'/task
        directory.mkdir(parents=True, exist_ok=True)
        (directory/'classes.txt').write_text('\n'.join(classes[task])+'\n', encoding='utf-8')
    valid = []
    verified_hashes = set()
    reuse = getattr(args, 'reuse_verified_root', None)
    if reuse:
        previous = json.loads((reuse/'outputs/validation_report.json').read_text(encoding='utf-8'))
        previous_manifest = reuse/'outputs/manifest.jsonl'
        if not (previous.get('passed') and previous.get('full_image_decode')
                and previous.get('manifest_sha256') == digest_file(previous_manifest)):
            raise ValueError('Previous image decode evidence or manifest fingerprint is invalid')
        verified_hashes = {r['sha256'] for r in rows(previous_manifest)}
    decoded_new = decoded_reused = 0
    for index, sample in enumerate(samples):
        if index % 10000 == 0:
            print(f'Inspect/hash images: {index}/{len(samples)}', flush=True)
        try:
            sample.sha256 = digest_file(sample.image)
            with Image.open(sample.image) as image:
                width, height = image.size
                if sample.sha256 in verified_hashes:
                    image.verify()
                    decoded_reused += 1
                else:
                    image.load()
                    decoded_new += 1
            if sample.width and (sample.width, sample.height) != (width, height):
                raise ValueError(f'Annotation dimensions {(sample.width,sample.height)} != image {(width,height)}')
            sample.width, sample.height = width, height
            sample.original_split = sample.split
            normalize(sample, report['issues'])
            if sample.split == 'auto':
                token = f'{config["seed"]}:{sample.sha256}'.encode()
                fraction = int(hashlib.sha256(token).hexdigest()[:16], 16)/16**16
                sample.split = 'val' if fraction < config['validation_fraction'] else 'train'
            valid.append(sample)
        except (ValueError, OSError, SyntaxError) as exc:
            report['quarantined'].append({'key': sample.key, 'reason': str(exc)})
    # Preserve held-out sets. Exclude lower-priority splits instead of moving test data into training.
    priority = {'test': 0, 'val': 1, 'train': 2}
    group_split = {}
    classification_labels = defaultdict(set)
    for sample in valid:
        if sample.task == 'classification':
            classification_labels[sample.sha256].add(sample.answer)
    conflict_groups = defaultdict(list)
    for sample in valid:
        if len(classification_labels.get(sample.sha256, set())) > 1:
            conflict_groups[sample.sha256].append(sample.key)
    dump(output/'outputs/classification_conflicts.json', [
        {'sha256': digest, 'labels': sorted(classification_labels[digest]), 'source_keys': keys}
        for digest, keys in sorted(conflict_groups.items())])
    report['classification_conflicts_resolved'] = True
    report['conflicting_unique_images_removed'] = len(conflict_groups)
    for sample in sorted(valid, key=lambda s: priority[s.split]):
        if sample.group:
            group_split.setdefault(sample.group, sample.split)
    seen = {}
    accepted = []
    for sample in sorted(valid, key=lambda s: (priority[s.split], s.source, s.key)):
        reason = None
        if len(classification_labels.get(sample.sha256, set())) > 1:
            reason = 'conflicting_classification_labels'
        elif sample.group and sample.split != group_split[sample.group]:
            reason = 'same_original_image_in_'+group_split[sample.group]
        elif sample.sha256 in seen:
            previous = seen[sample.sha256]
            reason = 'duplicate_image_of:'+previous.key
        if reason:
            report['excluded'].append({'key': sample.key, 'split': sample.split, 'reason': reason})
        else:
            seen[sample.sha256] = sample
            accepted.append(sample)
    stats = defaultdict(lambda: {'images': 0, 'objects': 0, 'negative_images': 0, 'classes': Counter()})
    handles = {}
    manifest_path = output/'outputs/manifest.jsonl'
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        for task in classes:
            for split in ('train', 'val', 'test'):
                handles[task, split] = (output/'data'/task/f'{split}_qwen.jsonl').open('w', encoding='utf-8')
                for part in ('images', 'labels'):
                    (output/'data'/task/part/split).mkdir(parents=True, exist_ok=True)
        with manifest_path.open('w', encoding='utf-8') as manifest:
            for index, sample in enumerate(accepted):
                if index % 10000 == 0:
                    print(f'Write images/labels/SFT: {index}/{len(accepted)}', flush=True)
                key_hash = hashlib.sha256(sample.key.encode()).hexdigest()[:20]
                relative = Path(sample.source)/(key_hash+sample.image.suffix.lower())
                task_root = output/'data'/sample.task
                image_relative = Path('images')/sample.split/relative
                materialize(sample.image, task_root/image_relative, mode)
                label_path = (task_root/'labels'/sample.split/relative).with_suffix('.txt')
                label_path.parent.mkdir(parents=True, exist_ok=True)
                stat = stats[sample.task+'/'+sample.split+'/'+sample.source]
                stat['images'] += 1
                if sample.task == 'detection':
                    label_text = '\n'.join(str(classes[sample.task].index(label))+' '+
                        ' '.join(format(v, '.17g') for v in yolo) for label, yolo, _ in sample.normalized)
                    answer = [{'label': label, 'bbox_2d': box} for label, _, box in sample.normalized]
                    stat['objects'] += len(answer)
                    stat['negative_images'] += not answer
                    stat['classes'].update(obj['label'] for obj in answer)
                    prompt = DET_PROMPT
                else:
                    label_text = str(classes[sample.task].index(sample.answer))
                    answer = {'label': sample.answer}
                    stat['classes'][sample.answer] += 1
                    prompt = CLS_PROMPT
                label_path.write_text(label_text+'\n' if label_text else '', encoding='utf-8')
                record = make_record(image_relative.as_posix(), prompt, answer)
                encoded = json.dumps(record, ensure_ascii=False)+'\n'
                handles[sample.task, sample.split].write(encoded)
                manifest.write(json.dumps({'task': sample.task, 'split': sample.split,
                    'source': sample.source, 'source_key': sample.key,
                    'source_image': sample.image.relative_to(args.source).as_posix(),
                    'original_split': sample.original_split, 'image': image_relative.as_posix(),
                    'sha256': sample.sha256, 'group': sample.group,
                    'width': sample.width, 'height': sample.height}, ensure_ascii=False)+'\n')
    finally:
        for handle in handles.values():
            handle.close()
    report['statistics'] = dict(stats)
    report['accepted_images'] = len(accepted)
    report['quarantined_images'] = len(report['quarantined'])
    report['excluded_images'] = len(report['excluded'])
    report['classes'] = classes
    report['image_integrity'] = {'all_accepted_images_decoded': True,
        'newly_decoded': decoded_new, 'previously_decoded': decoded_reused,
        'manifest_sha256': digest_file(manifest_path)}
    dump(output/'outputs/build_report.json', report)
    from prompt_variants import export
    export(output)
    print(f'Build complete: {len(accepted)} images; {len(report["quarantined"])} quarantined; '
          f'{len(report["excluded"])} excluded. See outputs/build_report.json', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=PROJECT.parent/'qwen3.5/Datasets')
    parser.add_argument('--output', type=Path, default=PROJECT)
    parser.add_argument('--config', type=Path, default=PROJECT/'configs/datasets.json')
    parser.add_argument('--image-mode', choices=('hardlink', 'copy'))
    parser.add_argument('--reuse-verified-root', type=Path,
                        help='Reuse full decode evidence only for unchanged image content from this prior build')
    args = parser.parse_args()
    args.source = args.source.resolve()
    if os.name == 'nt' and not str(args.source).startswith('\\\\?\\'):
        args.source = Path('\\\\?\\'+str(args.source))
    build(args)


if __name__ == '__main__':
    main()

"""Convert VOC2007 XML to the existing project's detection protocol; no GPU required."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from data_build.prompt_variants import category_prompt

CLASSES = 'aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor'.split()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--voc-root', type=Path, default=ROOT/'vocdata')
    p.add_argument('--output', type=Path, default=ROOT/'voc/data')
    p.add_argument('--train-split', choices=('train', 'trainval'), default='train')
    args = p.parse_args()
    source, output = args.voc_root.resolve(), args.output.resolve()
    # Never overwrite a dataset used by a running/resumable training job.
    if output.exists() and any(output.iterdir()):
        p.error(f'Output is not empty: {output}; choose a new --output')
    plans = [('train', source/'VOCdevkit-trainval/VOC2007', args.train_split),
             ('test', source/'VOCdevkit-test/VOC2007', 'test')]
    if args.train_split == 'train':
        plans.insert(1, ('val', source/'VOCdevkit-trainval/VOC2007', 'val'))
    task = output/'detection'
    task.mkdir(parents=True, exist_ok=True)
    (task/'classes.txt').write_text('\n'.join(CLASSES)+'\n', encoding='utf-8')
    prompt = category_prompt('detection', CLASSES)
    report = {'source': str(source), 'train_split': args.train_split,
              'difficult_policy': 'include_as_regular_objects', 'splits': {}}
    seen = set()
    for split, base, input_split in plans:
        ids = (base/'ImageSets/Main'/f'{input_split}.txt').read_text().split()
        stats = {'images': 0, 'objects': 0, 'difficult_objects': 0, 'dropped_tiny_boxes': 0}
        with (task/f'{split}_qwen_categories.jsonl').open('w', encoding='utf-8') as stream:
            for ident in ids:
                if ident in seen:
                    raise ValueError(f'Duplicate image across splits: {ident}')
                seen.add(ident)
                xml = ET.parse(base/'Annotations'/f'{ident}.xml').getroot()
                w, h = int(xml.findtext('size/width')), int(xml.findtext('size/height'))
                if min(w, h) <= 0:
                    raise ValueError(f'Invalid dimensions: {ident}')
                answer = []
                for obj in xml.findall('object'):
                    label = obj.findtext('name')
                    if label not in CLASSES:
                        raise ValueError(f'Unknown label in {ident}: {label}')
                    box = [float(obj.findtext('bndbox/'+key)) for key in ('xmin', 'ymin', 'xmax', 'ymax')]
                    if not all(math.isfinite(v) for v in box):
                        raise ValueError(f'Nonfinite box: {ident}')
                    # VOC coordinates are one-based inclusive; use zero-based edges.
                    box[0] -= 1
                    box[1] -= 1
                    if box[0] >= box[2] or box[1] >= box[3]:
                        raise ValueError(f'Invalid box: {ident}')
                    norm = [round(max(0, min(v, size))*1000/size) for v, size in zip(box, (w, h, w, h))]
                    if norm[0] >= norm[2] or norm[1] >= norm[3]:
                        stats['dropped_tiny_boxes'] += 1
                        continue
                    answer.append({'label': label, 'bbox_2d': norm})
                    stats['difficult_objects'] += int(obj.findtext('difficult', '0') == '1')
                image = base/'JPEGImages'/f'{ident}.jpg'
                relative = Path('images')/split/'VOC2007'/image.name
                dest = task/relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                # Hardlinks remain inside the prepared root; symlinks would fail
                # the shared loader's path containment check. Copy across filesystems.
                try:
                    os.link(image, dest)
                except OSError:
                    shutil.copy2(image, dest)
                row = {'image': relative.as_posix(), 'conversations': [
                    {'from': 'human', 'value': prompt},
                    {'from': 'gpt', 'value': json.dumps(answer, ensure_ascii=False)}]}
                stream.write(json.dumps(row, ensure_ascii=False)+'\n')
                stats['images'] += 1
                stats['objects'] += len(answer)
        report['splits'][split] = stats
        print(split, stats, flush=True)
    (output/'preparation_report.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print('Prepared:', output)


if __name__ == '__main__':
    main()

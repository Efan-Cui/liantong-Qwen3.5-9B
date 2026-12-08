"""Export fixed and dataset-category prompts over exactly the same examples."""
import argparse
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]


def category_prompt(task, categories, source=None):
    if not categories or len(categories) != len(set(categories)):
        raise ValueError('Expected a nonempty unique dataset category list')
    options = json.dumps(categories, ensure_ascii=False)
    if task == 'detection':
        return (
            '<image>\nDetect all objects belonging to the following categories:\n'
            + options + '.\n\n'
            'Return the detection results as a JSON array.\nEach object must contain:\n'
            '- "bbox_2d": [x1, y1, x2, y2]\n- "label": category\n\n'
            'Bounding boxes must use integer coordinates normalized to [0, 1000], '
            'in [x_min, y_min, x_max, y_max] order. '
            'Use only the listed category names. Return [] if no listed objects are present. '
            'Return JSON only.'
        )
    if task == 'classification':
        context = ('These categories represent flood water depth levels.\n\n'
                   if source == 'STURM-FLOODDEPTH' else '')
        return (
            '<image>\nClassify the image into exactly one of the following categories:\n'
            + options + '.\n\n'
            + context +
            'Return the classification result as a JSON object containing:\n'
            '- "label": category\n\n'
            'Use exactly one of the listed category names. Return JSON only.'
        )
    raise ValueError(f'Unknown task: {task}')


def read_rows(path):
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def export(root):
    categories = json.loads((root/'configs/dataset_categories.json').read_text(encoding='utf-8'))
    sources = {(r['task'], r['image']): r['source'] for r in read_rows(root/'outputs/manifest.jsonl')}
    counts = {}
    for task in ('detection', 'classification'):
        for split in ('train', 'val', 'test'):
            base = root/'data'/task
            count = 0
            with (base/f'{split}_qwen_categories.jsonl').open('w', encoding='utf-8') as output:
                for row in read_rows(base/f'{split}_qwen.jsonl'):
                    source = sources[task, row['image']]
                    allowed = categories[task][source]
                    answer = json.loads(row['conversations'][1]['value'])
                    labels = [x['label'] for x in answer] if task == 'detection' else [answer['label']]
                    if not set(labels).issubset(allowed):
                        raise ValueError(f'Answer label outside dataset vocabulary: {source}')
                    row['conversations'][0]['value'] = category_prompt(task, allowed, source)
                    output.write(json.dumps(row, ensure_ascii=False)+'\n')
                    count += 1
            counts[task+'/'+split] = count
    print('Exported category-prompt variant:', counts, flush=True)
    return counts


def validate(root):
    from itertools import zip_longest
    categories = json.loads((root/'configs/dataset_categories.json').read_text(encoding='utf-8'))
    sources = {(r['task'], r['image']): r['source'] for r in read_rows(root/'outputs/manifest.jsonl')}
    counts, errors = {}, []
    for task in ('detection', 'classification'):
        for split in ('train', 'val', 'test'):
            base = root/'data'/task
            count = 0
            for index, pair in enumerate(zip_longest(read_rows(base/f'{split}_qwen.jsonl'),
                    read_rows(base/f'{split}_qwen_categories.jsonl')), 1):
                fixed, variant = pair
                try:
                    if fixed is None or variant is None:
                        raise ValueError('Variant length mismatch')
                    source = sources[task, fixed['image']]
                    allowed = categories[task][source]
                    expected = json.loads(json.dumps(fixed))
                    expected['conversations'][0]['value'] = category_prompt(task, allowed, source)
                    if expected != variant:
                        raise ValueError('Records differ beyond the dataset-specific prompt')
                    answer = json.loads(variant['conversations'][1]['value'])
                    labels = [obj['label'] for obj in answer] if task == 'detection' else [answer['label']]
                    if not set(labels).issubset(allowed):
                        raise ValueError('Answer label not in prompt vocabulary')
                    count += 1
                except (ValueError, KeyError, TypeError) as exc:
                    errors.append(f'{task}/{split}:{index}: {exc}')
            counts[task+'/'+split] = count
    report = {'passed': not errors, 'counts': counts, 'errors': errors,
              'rule': 'Dataset-wide vocabulary (ODinW per subset); never image-specific ground-truth label lists',
              'shared_images_and_answers': True}
    (root/'outputs/prompt_variants_report.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=PROJECT)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    if not args.validate_only:
        export(args.root)
    report = validate(args.root)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report['passed'] else 1)

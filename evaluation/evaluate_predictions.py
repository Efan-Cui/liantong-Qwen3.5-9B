"""Offline metrics with code-fence support and separate strict-format rates."""
import argparse
from collections import Counter
import contextlib
import io
import json
import re
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from evaluation_data import PROJECT, fingerprint, load_samples, read_jsonl
from inference_protocol import strict_json, strip_json_fence, validate_answer

# User-specified confidence: 100 percent, represented as 1.0 in COCO results.
DETECTION_CONFIDENCE_PERCENT = 100
DETECTION_SCORE = DETECTION_CONFIDENCE_PERCENT / 100.0


def assess(sample, prediction, allow_markdown=True):
    try:
        truth = validate_answer(strict_json(sample['target']), sample)
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f'Invalid ground truth for {sample["id"]}; source={sample["source"]}; '
                         f'allowed classes={sample["classes"]!r}: {exc}. '
                         'Check dataset labels against the category configuration and actual prompt.') from exc
    result = {'sample': sample, 'truth': truth, 'answer': None, 'json_valid': False,
              'protocol_valid': False, 'strict_json_valid': False,
              'strict_protocol_valid': False, 'markdown_unwrapped': False,
              'missing': prediction is None,
              'generation_error': bool(prediction and prediction.get('error')),
              'truncated': bool(prediction and prediction.get('truncated')), 'error': None}
    if prediction is None or prediction.get('error'):
        result['error'] = 'missing_prediction' if prediction is None else prediction['error']
        return result
    try:
        answer = strict_json(prediction['text'])
        result['strict_json_valid'] = True
        validate_answer(answer, sample)
        result['strict_protocol_valid'] = True
    except (ValueError, TypeError, KeyError):
        pass
    try:
        text = prediction['text']
        if allow_markdown and isinstance(text, str):
            normalized = strip_json_fence(text)
            result['markdown_unwrapped'] = normalized != text.strip()
            text = normalized
        answer = strict_json(text)
        result['json_valid'] = True
        result['answer'] = validate_answer(answer, sample)
        result['protocol_valid'] = True
    except (ValueError, TypeError, KeyError) as exc:
        result['error'] = str(exc)
    return result


def common_metrics(records):
    n = len(records)
    return {'samples': n,
            **{key: sum(bool(row[key]) for row in records)
               for key in ('missing', 'generation_error', 'truncated')},
            'json_valid_rate': sum(row['json_valid'] for row in records)/n,
            'strict_json_valid_rate': sum(row['strict_json_valid'] for row in records)/n,
            'strict_protocol_valid_rate': sum(row['strict_protocol_valid'] for row in records)/n,
            'markdown_recovered': sum(row['markdown_unwrapped'] and row['protocol_valid'] for row in records),
            'protocol_valid_rate': sum(row['protocol_valid'] for row in records)/n}


def classification_metrics(records):
    true_labels = sorted({r['truth']['label'] for r in records})
    labels = sorted(set(true_labels) | {r['answer']['label'] for r in records if r['protocol_valid']})
    confusion = {label: Counter() for label in labels}
    correct = 0
    for row in records:
        true = row['truth']['label']
        pred = row['answer']['label'] if row['protocol_valid'] else '__invalid__'
        confusion[true][pred] += 1
        correct += true == pred
    per_class = {}
    for label in labels:
        tp = confusion[label][label]
        support = sum(confusion[label].values())
        predicted = sum(c[label] for c in confusion.values())
        precision, recall = tp/predicted if predicted else 0, tp/support if support else 0
        per_class[label] = {'support': support, 'precision': precision, 'recall': recall,
                            'f1': 2*tp/(support+predicted) if support+predicted else 0}
    return {**common_metrics(records), 'accuracy': correct/len(records),
            'macro_f1_present_gt_classes': sum(per_class[c]['f1'] for c in true_labels)/len(true_labels),
            'per_class': per_class, 'confusion_matrix': {k: dict(v) for k, v in confusion.items()}}


def iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return intersection / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection)


def match_counts(truth, prediction):
    """Maximum-cardinality same-class matching at IoU >= .5, independent of scores."""
    edges = [[j for j, gt in enumerate(truth)
              if pred['label'] == gt['label'] and iou(pred['bbox_2d'], gt['bbox_2d']) >= .5]
             for pred in prediction]
    matched = {}

    def augment(i, visited):
        for j in edges[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in matched or augment(matched[j], visited):
                matched[j] = i
                return True
        return False

    tp = sum(augment(i, set()) for i in range(len(prediction)))
    return tp, len(prediction)-tp, len(truth)-tp


def coco_metrics(records, max_dets=100):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    labels = sorted({label for row in records for label in row['sample']['classes']})
    category_ids = {label: i+1 for i, label in enumerate(labels)}
    dataset = {'info': {}, 'images': [], 'annotations': [],
               'categories': [{'id': value, 'name': key} for key, value in category_ids.items()]}
    predictions = []
    for image_id, row in enumerate(records, 1):
        sample = row['sample']
        dataset['images'].append({'id': image_id, 'width': sample['width'], 'height': sample['height']})
        for is_gt, objects in ((True, row['truth']), (False, row['answer'] or [])):
            for obj in objects:
                x1, y1, x2, y2 = [v*size/1000 for v, size in zip(
                    obj['bbox_2d'], [sample['width'], sample['height']]*2)]
                box = [x1, y1, x2-x1, y2-y1]
                annotation = {'image_id': image_id, 'category_id': category_ids[obj['label']], 'bbox': box}
                if is_gt:
                    annotation.update(id=len(dataset['annotations'])+1, area=box[2]*box[3], iscrowd=0)
                    dataset['annotations'].append(annotation)
                else:
                    annotation['score'] = DETECTION_SCORE
                    predictions.append(annotation)
    if not dataset['annotations']:
        return {'AP': None, 'AP50': None, 'AP75': None, 'AR': None, 'max_dets': max_dets}
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = dataset
        gt.createIndex()
        if predictions:
            dt = gt.loadRes(predictions)
        else:
            dt = COCO()
            dt.dataset = {**dataset, 'annotations': []}
            dt.createIndex()
        evaluator = COCOeval(gt, dt, 'bbox')
        evaluator.params.maxDets = [1, 10, max_dets]
        evaluator.evaluate()
        evaluator.accumulate()
        # Direct extraction supports custom maxDets; summarize() hard-codes 100 for AP.
        precision = evaluator.eval['precision'][:, :, :, 0, 2]
        recall = evaluator.eval['recall'][:, :, 0, 2]

        def mean_valid(array):
            valid = array[array > -1]
            return float(valid.mean()) if valid.size else None

        return {'AP': mean_valid(precision), 'AP50': mean_valid(precision[0]),
                'AP75': mean_valid(precision[5]), 'AR': mean_valid(recall), 'max_dets': max_dets}


def detection_metrics(records, max_dets=100):
    tp = fp = fn = negatives = negative_fp = 0
    for row in records:
        predictions = row['answer'] or []
        a, b, c = match_counts(row['truth'], predictions)
        tp, fp, fn = tp+a, fp+b, fn+c
        if not row['truth']:
            negatives += 1
            negative_fp += bool(predictions)
    coco = coco_metrics(records, max_dets)
    return {**common_metrics(records), 'mAP': coco['AP'], 'mAP50': coco['AP50'], 'mAP75': coco['AP75'],
            'confidence_percent': DETECTION_CONFIDENCE_PERCENT,
            'tp_iou50': tp, 'fp_iou50': fp, 'fn_iou50': fn,
            'precision_iou50': tp/(tp+fp) if tp+fp else 0,
            'recall_iou50': tp/(tp+fn) if tp+fn else 0,
            'f1_iou50': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
            'negative_images': negatives, 'negative_images_with_fp': negative_fp,
            'coco_equal_score': coco}


def evaluate(samples, predictions, max_dets=100):
    indexed = {}
    expected = {s['id'] for s in samples}
    for pred in predictions:
        if pred['id'] in indexed or pred['id'] not in expected:
            raise ValueError(f'Duplicate or unexpected prediction id: {pred["id"]}')
        indexed[pred['id']] = pred
    records = [assess(sample, indexed.get(sample['id'])) for sample in samples]
    report = {'selected_data_sha256': fingerprint(samples), 'selected_samples': len(samples),
              'prediction_records': len(indexed),
              'metric_protocol': {'primary_detection': 'COCO bbox mAP@[0.50:0.05:0.95]',
                                  'primary_classification': 'accuracy: correct / all selected classification samples',
                                  'value_range': [0, 1], 'confidence_percent': DETECTION_CONFIDENCE_PERCENT,
                                  'coco_score': DETECTION_SCORE, 'max_dets': max_dets,
                                  'output_parsing': 'complete_json_or_single_markdown_json_block'},
              'notes': ['Missing/malformed outputs remain in denominators. Invalid detection arrays become empty predictions.',
                        'Metrics accept one complete JSON/unlabelled Markdown block. strict_* rates evaluate the original text without unwrapping.',
                        'COCO AP uses score=1.0 in generated order; ties affect AP. This is not confidence-ranked detector AP.',
                        'Ground truth is the prepared JSONL (0..1000 quantization), not the original benchmark annotations.',
                        'IoU50 F1 uses all boxes with maximum-cardinality matching; COCO uses the stated maxDets limit.'],
              'tasks': {}}
    for task in ('detection', 'classification'):
        selected = [r for r in records if r['sample']['task'] == task]
        if not selected:
            continue
        metric = (lambda rows: detection_metrics(rows, max_dets)) if task == 'detection' else classification_metrics
        report['tasks'][task] = {'overall': metric(selected), 'by_source': {
            source: metric([r for r in selected if r['sample']['source'] == source])
            for source in sorted({r['sample']['source'] for r in selected})}}
    detection = report['tasks'].get('detection', {})
    classification = report['tasks'].get('classification', {})
    source_maps = [row['mAP'] for row in detection.get('by_source', {}).values() if row['mAP'] is not None]
    report['primary_metrics'] = {
        'detection_mAP': detection.get('overall', {}).get('mAP'),
        'detection_mAP50': detection.get('overall', {}).get('mAP50'),
        'detection_mAP75': detection.get('overall', {}).get('mAP75'),
        'classification_ACC': classification.get('overall', {}).get('accuracy'),
        'detection_source_macro_mAP': sum(source_maps)/len(source_maps) if source_maps else None,
    }
    failures = [{'id': r['sample']['id'], 'error': r['error']} for r in records if r['error']]
    return report, failures


def classes_from_detection_prompts(samples):
    """Explicit offline repair of stale class metadata, never derive classes from GT."""
    changed, source_classes, result = {}, {}, []
    for sample in samples:
        if sample['task'] != 'detection':
            result.append(sample)
            continue
        match = re.search(r'Detect all objects belonging to the following categories:\s*'
                          r'(\[[\s\S]*?\])\s*\.', sample['prompt'])
        if not match:
            raise ValueError(f'Cannot locate the standard category list in prompt: {sample["id"]}')
        classes = strict_json(match.group(1))
        if (not isinstance(classes, list) or not classes
                or any(not isinstance(c, str) or not c for c in classes)
                or len(set(classes)) != len(classes)):
            raise ValueError(f'Invalid category list in prompt: {sample["id"]}')
        source = sample['source']
        if source in source_classes and source_classes[source] != classes:
            raise ValueError(f'Inconsistent prompt category lists within source: {source}')
        source_classes[source] = classes
        if classes != sample['classes']:
            changed[source] = {'configured_classes': sample['classes'], 'prompt_classes': classes}
        result.append({**sample, 'classes': classes})
    return result, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True, help='Directory created by run_evaluation.py')
    parser.add_argument('--project-root', type=Path, default=PROJECT)
    parser.add_argument('--data-root', type=Path, help='Override saved data location when recomputing metrics')
    parser.add_argument('--max-dets', type=int, default=100)
    parser.add_argument('--classes-from-prompt', action='store_true',
                        help='Explicitly use detection prompt categories after verifying the original data fingerprint')
    args = parser.parse_args()
    if args.max_dets < 10:
        parser.error('--max-dets must be >= 10')
    metadata = json.loads((args.run_dir/'run.json').read_text(encoding='utf-8'))
    selection = dict(metadata['selection'])
    if args.data_root is not None:
        selection['data_root'] = str(args.data_root.resolve())
    samples = load_samples(args.project_root, **selection)
    if fingerprint(samples) != metadata['selected_data_sha256']:
        raise ValueError('Evaluation data changed since generation')
    corrections = {}
    if args.classes_from_prompt:
        if selection.get('prompt_version', 'categories') != 'categories':
            parser.error('--classes-from-prompt requires category prompts')
        samples, corrections = classes_from_detection_prompts(samples)
        print('Category metadata corrections:', json.dumps(corrections, ensure_ascii=False), flush=True)
    report, failures = evaluate(samples, read_jsonl(args.run_dir/'predictions.jsonl'), args.max_dets)
    if args.classes_from_prompt:
        report['effective_evaluation_data_sha256'] = report['selected_data_sha256']
        report['selected_data_sha256'] = metadata['selected_data_sha256']
        report['category_metadata_corrections'] = corrections
        report['metric_protocol']['allowed_classes_source'] = 'original_detection_prompt'
        report['notes'].append('Original data fingerprint verified before replacing class metadata with '
                               'the category list already present in each detection prompt. '
                               'Targets and predictions were not renamed or changed.')
    for name, value in [('metrics.json', report), ('invalid_predictions.json', failures)]:
        (args.run_dir/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

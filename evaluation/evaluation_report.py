"""Offline three-task evaluation with pooled general/specialized metrics."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from evaluation_data import PROJECT, fingerprint, read_jsonl
from evaluation_understanding import domain, load_samples
from evaluate_predictions import assess, classification_metrics, match_counts, iou, detection_metrics, classes_from_detection_prompts
from understanding_metrics import assess_understanding, understanding_metrics


def evaluate(samples, predictions, max_dets=100):
    if max_dets < 10:
        raise ValueError('max_dets must be >= 10')
    expected = {s['id'] for s in samples}; indexed = {}
    for row in predictions:
        if row['id'] not in expected or row['id'] in indexed:
            raise ValueError(f'Unexpected/duplicate prediction: {row["id"]}')
        indexed[row['id']] = row
    records = [(assess_understanding if s['task'] == 'understanding' else assess)(s, indexed.get(s['id'])) for s in samples]
    report = {'schema_version': 3, 'selected_data_sha256': fingerprint(samples),
              'selected_samples': len(samples), 'prediction_records': len(indexed),
              'metric_protocol': {'max_dets': max_dets},
              'notes': [
                  'General_ sources are general; all other sources are specialized.',
                  'Domain scores are recomputed on pooled records, never averages of source AP.',
                  'Detection AP uses prepared 0..1000 GT, COCO interpolation and equal score=1; order breaks ties.',
                  'mAP50 is the unweighted mean of AP50 over classes with GT in the evaluated subset.',
                  'Malformed or missing detections become empty predictions; all GT remain in denominators.',
                  'IoU50 F1 uses all boxes and maximum same-class matching; AP uses max_dets per image/category.',
                  'Understanding ACC covers all selected numeric/choice/exact questions; missing or failed predictions count as incorrect.',
                  'No combined scalar averages classification accuracy, detection AP and understanding accuracy.'
              ], 'tasks': {}, 'primary_metrics': {}}
    for task in ('detection', 'classification', 'understanding'):
        selected = [r for r in records if r['sample']['task'] == task]
        if not selected:
            continue
        metric = {'detection': lambda rr: detection_metrics(rr, max_dets),
                  'classification': classification_metrics, 'understanding': understanding_metrics}[task]
        result = {'overall': metric(selected), 'by_domain': {}, 'by_source': {}}
        for name in ('general', 'specialized'):
            rows = [r for r in selected if domain(r['sample']['source']) == name]
            result['by_domain'][name] = metric(rows) if rows else {'samples': 0, 'status': 'no_samples'}
        for source in sorted({r['sample']['source'] for r in selected}):
            rows = [r for r in selected if r['sample']['source'] == source]
            result['by_source'][source] = metric(rows)
            if task == 'understanding':
                result['by_source'][source]['by_group'] = {
                    group: metric([r for r in rows if r['sample']['group'] == group])
                    for group in sorted({r['sample']['group'] for r in rows})}
        report['tasks'][task] = result
        keys = {'detection': ('mAP50', 'mAP', 'mAP75'), 'classification': ('accuracy',),
                'understanding': ('qa_accuracy',)}[task]
        report['primary_metrics'][task] = {scope: {k: value.get(k) for k in keys}
                                         for scope, value in {'overall': result['overall'], **result['by_domain']}.items()}
    detection = report['tasks'].get('detection', {})
    classification = report['tasks'].get('classification', {})
    source_maps = [row['mAP'] for row in detection.get('by_source', {}).values() if row['mAP'] is not None]
    report['primary_metrics'].update({
        'detection_mAP': detection.get('overall', {}).get('mAP'),
        'detection_mAP50': detection.get('overall', {}).get('mAP50'),
        'detection_mAP75': detection.get('overall', {}).get('mAP75'),
        'classification_ACC': classification.get('overall', {}).get('accuracy'),
        'detection_source_macro_mAP': sum(source_maps)/len(source_maps) if source_maps else None,
    })
    failures = [{'id': r['sample']['id'], 'error': r['error']}
                for r in records if r['error']]
    return report, failures


def save_report(output, report, failures):
    output = Path(output)
    for name, value in [('metrics.json', report), ('invalid_predictions.json', failures)]:
        tmp = output/(name+'.tmp')
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        tmp.replace(output/name)
    lines = ['# Evaluation summary', '',
             'Scores are percentages. General sources start with `General_`; other sources are specialized.', '',
             '| Task | Scope/source | Samples | Metric | Score |', '|---|---|---:|---|---:|']
    def value(v):
        return 'N/A' if v is None else f'{100*v:.4f}%'
    for task, result in report['tasks'].items():
        keys = {'detection': ('mAP50', 'mAP', 'mAP75'), 'classification': ('accuracy',),
                'understanding': ('qa_accuracy',)}[task]
        for scope, row in {'overall': result['overall'], **result['by_domain'], **result['by_source']}.items():
            for key in keys:
                lines.append(f'| {task} | {scope} | {row["samples"]} | {key} | {value(row.get(key))} |')
    lines += ['', '## Protocol', ''] + ['- '+note for note in report['notes']]
    for task, result in report['tasks'].items():
        if task == 'detection':
            for scope, row in {'overall': result['overall'], **result['by_domain'], **result['by_source']}.items():
                if not row.get('per_class'):
                    continue
                lines += ['', '## Detection: '+scope, '', '| Class | GT boxes | AP50 |', '|---|---:|---:|']
                for label, item in row.get('per_class', {}).items():
                    lines.append(f'| {label} | {item["gt_boxes"]} | {value(item["AP50"])} |')
    (output/'SUMMARY.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def export_understanding(output, samples, predictions):
    indexed = {p['id']: p for p in predictions}
    with (Path(output)/'understanding_predictions.jsonl').open('w', encoding='utf-8') as stream:
        for s in samples:
            if s['task'] != 'understanding':
                continue
            p = indexed.get(s['id'], {})
            row = {'id': s['id'], 'source': s['source'], 'group': s['group'],
                   'domain': domain(s['source']), 'task_type': s['task_type'],
                   'prediction': p.get('text', ''),
                   'error': p.get('error') if s['id'] in indexed else 'missing_prediction',
                   'truncated': p.get('truncated', False), 'annotation': s['annotation']}
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--project-root', type=Path, default=PROJECT)
    p.add_argument('--data-root', type=Path)
    p.add_argument('--max-dets', type=int, default=100)
    args = p.parse_args()
    run = json.loads((args.run_dir/'run.json').read_text(encoding='utf-8'))
    selection = dict(run['selection'])
    if args.data_root:
        selection['data_root'] = str(args.data_root.resolve())
    samples = load_samples(args.project_root, **selection)
    if fingerprint(samples) != run['selected_data_sha256']:
        raise ValueError('Data or annotation metadata changed since generation')
    predictions = list(read_jsonl(args.run_dir/'predictions.jsonl'))
    report, failures = evaluate(samples, predictions, args.max_dets)
    save_report(args.run_dir, report, failures)
    export_understanding(args.run_dir, samples, predictions)
    print(json.dumps(report['primary_metrics'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

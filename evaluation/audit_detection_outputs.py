"""Offline, conservative output recovery and reproducible GT/prediction review."""
import argparse
import csv
from functools import lru_cache
import json
import random
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from evaluate_predictions import assess, evaluate, load_samples, match_counts, strict_json, validate_answer, fingerprint
from inference_protocol import strip_json_fence

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261013


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def alias(answer):
    changed = False
    if isinstance(answer, list):
        for obj in answer:
            if isinstance(obj, dict) and set(obj) == {'label', 'bbox__2d'}:
                obj['bbox_2d'] = obj.pop('bbox__2d')
                changed = True
    return changed


def recover(pred, sample):
    original = assess(sample, pred, allow_markdown=False)
    if original['missing'] or original['generation_error']:
        return None, 'invalid', original['error'], []
    if original['protocol_valid']:
        return original['answer'], 'strict', None, []
    if not isinstance(pred.get('text'), str):
        return None, 'invalid', 'Expected prediction text string', []
    text = pred['text'].strip()
    steps = []
    unwrapped = strip_json_fence(text)
    if unwrapped != text:
        steps.append('markdown_fence')
        text = unwrapped
    try:
        answer = strict_json(text)
        if alias(answer):
            steps.append('bbox__2d_alias')
        validate_answer(answer, sample)
        return answer, '+'.join(steps) or 'normalized', None, []
    except (ValueError, TypeError, KeyError) as exc:
        error = str(exc)
    # Diagnostic only: retain complete valid objects from an incomplete array.
    # These do not enter complete-answer metrics and missing coordinates are never guessed.
    partial = []
    if text.startswith('['):
        pos = 1
        decoder = json.JSONDecoder()
        while pos < len(text):
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos >= len(text) or text[pos] == ']':
                break
            try:
                _, end = decoder.raw_decode(text, pos)
                obj = strict_json(text[pos:end])
                alias([obj])
                try:
                    validate_answer([obj], sample)
                    partial.append(obj)
                except (ValueError, TypeError, KeyError):
                    pass
                pos = end
                while pos < len(text) and text[pos].isspace():
                    pos += 1
                if pos < len(text) and text[pos] == ',':
                    pos += 1
                else:
                    break
            except (ValueError, TypeError, KeyError):
                break
    return None, 'invalid', error, partial


@lru_cache(maxsize=16)
def font(size):
    for candidate in ('DejaVuSans.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                      'C:/Windows/Fonts/arial.ttf'):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def panel(image, objects, color, title):
    im = image.copy()
    scale = min(900/im.width, 720/im.height)
    im = im.resize((round(im.width*scale), round(im.height*scale)), Image.Resampling.LANCZOS)
    canvas = Image.new('RGB', (920, 790), '#111827')
    xoff, yoff = (920-im.width)//2, 55+(720-im.height)//2
    canvas.paste(im, (xoff, yoff))
    d = ImageDraw.Draw(canvas)
    d.text((16, 12), title, font=font(23), fill=color)
    for obj in objects:
        x1, y1, x2, y2 = obj['bbox_2d']
        box = (xoff+x1*im.width/1000, yoff+y1*im.height/1000,
               xoff+x2*im.width/1000, yoff+y2*im.height/1000)
        d.rectangle(box, outline=color, width=2)
        label = obj['label']
        label_font = font(14)
        w = d.textlength(label, font=label_font)
        tx = min(box[0], canvas.width-w-3)
        ty = max(yoff, box[1]-17)
        d.rectangle((tx, ty, tx+w+3, ty+17), fill='#111827')
        d.text((tx+1, ty), label, font=label_font, fill=color)
    return canvas


def visuals(samples, audits, output, data_root, count, seed):
    count = min(count, len(samples))
    directory = output / 'comparisons'
    directory.mkdir(exist_ok=True)
    chosen = random.Random(seed).sample(samples, count)
    saved, selected = [], []
    for i, sample in enumerate(chosen, 1):
        audit = audits[sample['id']]
        truth = strict_json(sample['target'])
        predicted = audit['answer'] or []
        tp, fp, fn = match_counts(truth, predicted)
        with Image.open(data_root / sample['task'] / sample['image']) as f:
            image = f.convert('RGB')
        left = panel(image, truth, '#4ade80', f'GROUND TRUTH: {len(truth)} boxes')
        right = panel(image, predicted, '#fb7185', f'PREDICTION: {len(predicted)} boxes | {audit["status"]}')
        combined = Image.new('RGB', (1840, 880), '#111827')
        combined.paste(left, (0, 90))
        combined.paste(right, (920, 90))
        d = ImageDraw.Draw(combined)
        d.text((18, 8), f'{i:02d} | {sample["source"]} | {Path(sample["image"]).name}', font=font(23), fill='white')
        d.text((18, 43), f'IoU >= 0.50, same class: TP={tp}  FP={fp}  FN={fn} | Strict originally: {audit["strict_valid"]} | seed={seed}', font=font(21), fill='#cbd5e1')
        path = directory / f'{i:02d}_{Path(sample["image"]).stem}.jpg'
        combined.save(path, quality=93)
        saved.append(combined)
        selected.append({'index': i, 'id': sample['id'], 'source': sample['source'], 'status': audit['status'], 'strict_valid': audit['strict_valid'], 'tp': tp, 'fp': fp, 'fn': fn, 'ground_truth': truth, 'prediction': predicted, 'file': path.relative_to(output).as_posix()})
    for page in range((count+9)//10):
        sheet = Image.new('RGB', (1840, 2200), '#111827')
        for j, im in enumerate(saved[page*10:(page+1)*10]):
            thumb = im.resize((920, 440))
            sheet.paste(thumb, ((j%2)*920, (j//2)*440))
        sheet.save(output / f'contact_sheet_{page+1}.jpg', quality=92)
    saved[0].save(output / 'comparisons.pdf', save_all=True, append_images=saved[1:], resolution=140)
    dump(output / 'selected_images.json', {'seed': seed, 'sampling': f'uniform without replacement across all {len(samples)} evaluated detection images; no selection by quality or format status', 'samples': selected})
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, help='Default: run-dir/reparse_audit; must be empty')
    parser.add_argument('--project-root', type=Path, default=ROOT)
    parser.add_argument('--data-root', type=Path, help='Override the data location stored in run.json')
    parser.add_argument('--count', type=int, default=30)
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error('--count must be positive')
    RUN = args.run_dir.resolve()
    OUT = (args.output_dir or RUN/'reparse_audit').resolve()
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f'Audit output is not empty: {OUT}; choose a new --output-dir')
    predictions = [json.loads(s) for s in (RUN/'predictions.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    baseline = json.loads((RUN/'metrics.json').read_text(encoding='utf-8'))
    metadata = json.loads((RUN/'run.json').read_text(encoding='utf-8'))
    selection = dict(metadata['selection'])
    data_root = (args.data_root or Path(selection.get('data_root') or args.project_root/'data')).resolve()
    selection['data_root'] = str(data_root)
    print('Loading local test samples and image dimensions...', flush=True)
    samples = load_samples(args.project_root, **selection)
    if fingerprint(samples) != metadata['selected_data_sha256'] or fingerprint(samples) != baseline['selected_data_sha256']:
        raise ValueError('Evaluation data differ from the original run/metrics')
    by_id = {p['id']: p for p in predictions}
    if len(by_id) != len(predictions) or set(by_id) != {s['id'] for s in samples}:
        raise ValueError('Expected exactly one prediction for each selected sample')
    samples = [s for s in samples if s['task'] == 'detection']
    if not samples:
        raise ValueError('No detection samples in this run')
    max_dets = baseline.get('metric_protocol', {}).get('max_dets', 100)
    audits, normalized, counts, reasons = {}, [], Counter(), Counter()
    strict_records = []
    for sample in samples:
        pred = by_id[sample['id']]
        strict = assess(sample, pred, allow_markdown=False)
        strict_records.append(strict)
        answer, status, error, partial = recover(pred, sample)
        counts[status] += 1
        if error:
            reasons['truncated' if pred.get('truncated') else error] += 1
        audits[sample['id']] = {'id': sample['id'], 'source': sample['source'], 'strict_valid': strict['protocol_valid'], 'status': status, 'truncated': pred.get('truncated', False), 'answer': answer, 'error': error, 'diagnostic_valid_objects': partial}
        result = dict(pred)
        if answer is not None:
            result['text'] = json.dumps(answer, ensure_ascii=False, separators=(',', ':'))
        result['reparse_status'] = status
        normalized.append(result)
    original_valid = sum(r['protocol_valid'] for r in strict_records)
    original_metrics = baseline['tasks']['detection']['overall']
    strict_rate = original_metrics.get('strict_protocol_valid_rate')
    if strict_rate is None and 'output_parsing' not in baseline.get('metric_protocol', {}):
        strict_rate = original_metrics['protocol_valid_rate']  # legacy strict-only report
    if strict_rate is not None and abs(original_valid / len(samples) - strict_rate) >= 1e-12:
        raise ValueError('Strict-format rate differs from the saved report; verify predictions and metrics')
    OUT.mkdir(parents=True, exist_ok=True)
    dump(OUT/'audit_records.json', list(audits.values()))
    with (OUT/'predictions_normalized.jsonl').open('w', encoding='utf-8') as f:
        for p in normalized:
            f.write(json.dumps(p, ensure_ascii=False)+'\n')
    print('Recovery counts:', dict(counts), dict(reasons), flush=True)
    print('Recomputing COCO metrics over all samples...', flush=True)
    evaluated = evaluate(samples, normalized, max_dets=max_dets)
    # evaluate returns a report plus invalid list in this project.
    report = evaluated[0] if isinstance(evaluated, tuple) else evaluated
    dump(OUT/'metrics_normalized.json', report)
    recovered_records = [assess(s, p) for s, p in zip(samples, normalized) if audits[s['id']]['status'] not in ('strict', 'invalid')]
    recovered_tp = recovered_fp = recovered_fn = 0
    with_matches = exact = correct_empty = 0
    for r in recovered_records:
        tp, fp, fn = match_counts(r['truth'], r['answer'])
        recovered_tp += tp
        recovered_fp += fp
        recovered_fn += fn
        with_matches += tp > 0
        exact += fp == 0 and fn == 0
        correct_empty += not r['truth'] and not r['answer']
    summary = {'samples': len(samples), 'original_valid': original_valid, 'recovered_complete': len(recovered_records), 'final_valid': len(samples)-counts['invalid'], 'status_counts': dict(counts), 'remaining_invalid_reasons': dict(reasons), 'remaining_with_some_complete_valid_objects': sum(bool(a['diagnostic_valid_objects']) for a in audits.values() if a['status']=='invalid'), 'recovered_detection_quality_iou50': {'images_with_at_least_one_true_positive': with_matches, 'images_with_no_false_positives_or_misses': exact, 'correct_empty_images': correct_empty, 'tp': recovered_tp, 'fp': recovered_fp, 'fn': recovered_fn}, 'original_overall': baseline['tasks']['detection']['overall'], 'normalized_overall': report['tasks']['detection']['overall'], 'data_fingerprint_matches_original': True, 'rules': ['Only remove Markdown fences and normalize bbox__2d to bbox_2d.', 'Require a complete JSON array, exact fields, allowed classes, nondegenerate integer boxes in [0,1000].', 'No clipping, guessed coordinates, removed bad objects, or ground-truth-guided repairs.', 'Invalid outputs remain in all-sample denominators; diagnostic partial objects excluded.', 'COCO scores stay 1.0 and maxDets stays 100, matching original evaluation.']}
    summary['rules'][-1] = f'COCO scores stay 1.0 and maxDets stays {max_dets}, matching original evaluation.'
    summary['original_run_data_sha256'] = metadata['selected_data_sha256']
    summary['scope'] = 'detection samples from the saved run selection'
    print(f'Rendering up to {args.count} uniform random comparisons...', flush=True)
    selected = visuals(samples, audits, OUT, data_root, args.count, args.seed)
    summary['random_image_status_counts'] = dict(Counter(s['status'] for s in selected))
    dump(OUT/'summary.json', summary)
    with (OUT/'by_source.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['source','samples','original_valid','reparsed_valid','original_mAP','reparsed_mAP','original_mAP50','reparsed_mAP50'])
        for source, new in report['tasks']['detection']['by_source'].items():
            old = baseline['tasks']['detection']['by_source'][source]
            writer.writerow([source,new['samples'],round(old['protocol_valid_rate']*old['samples']),round(new['protocol_valid_rate']*new['samples']),old['mAP'],new['mAP'],old['mAP50'],new['mAP50']])
    old, new = summary['original_overall'], summary['normalized_overall']
    lines = ['# 检测输出复核报告', '', f'共 {len(samples):,} 张；本地测试数据指纹与原评测一致。原始报告及 predictions.jsonl 未覆盖。', '', f'- 原严格格式有效：{original_valid:,}；新增完整可解析：{len(recovered_records):,}；最终完整有效：{summary["final_valid"]:,}；仍无效：{counts["invalid"]}。', f'- 恢复方式：{dict(counts)}。', f'- 剩余无效原因：{dict(reasons)}。', '- 只去除代码块外壳、修正 bbox__2d 字段；未裁剪坐标、补全截断答案或根据真实框修复预测。', '', '| 指标 | 原报告 | 格式恢复后 |', '| --- | ---: | ---: |']
    for key in ['protocol_valid_rate','mAP','mAP50','mAP75','precision_iou50','recall_iou50','f1_iou50']:
        old_value = 'N/A' if old[key] is None else f'{old[key]*100:.4f}%'
        new_value = 'N/A' if new[key] is None else f'{new[key]*100:.4f}%'
        lines.append(f'| {key} | {old_value} | {new_value} |')
    lines += ['', f'新增恢复样本中，{with_matches:,} 张至少有一个同类别 IoU≥0.5 的正确框；{exact:,} 张无误检且无漏检（其中 {correct_empty} 张为正确空预测）。格式有效不代表检测全部正确。', '', f'- 指标分母始终包含全部所选检测图片，无效答案按空预测计；COCO 沿用 score=1.0、maxDets={max_dets}。', '- 截断或含无效框样本中的完整合法对象仅写入 audit_records.json 的 diagnostic_valid_objects，不计入主结果。', '', f'## 随机 {len(selected)} 张对比', '', f'固定随机种子 {args.seed}，从所选检测图片均匀无放回抽样，不按结果好坏筛选。左侧绿色为真实框，右侧红色为重新解析后的预测框。无效输出按空预测显示。', '', '- [对比 PDF](comparisons.pdf)', '- [分来源指标](by_source.csv)', '']
    lines.extend(f'- [缩略总览 {page+1}](contact_sheet_{page+1}.jpg)' for page in range((len(selected)+9)//10))
    lines.extend(f'- [{s["index"]:02d} {s["source"]}]({s["file"]})：{s["status"]}，TP={s["tp"]} / FP={s["fp"]} / FN={s["fn"]}' for s in selected)
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()

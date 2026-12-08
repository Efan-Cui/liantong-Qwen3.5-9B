"""Promote dataset-wide category prompts to all existing conversation files."""
import hashlib
import json
import shutil
from pathlib import Path

from prompt_variants import category_prompt

ROOT = Path(__file__).resolve().parents[2]


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out = ROOT / 'data_outputs'
    backup = ROOT / '.history/before_category_ranges_20261010'
    if backup.exists():
        raise RuntimeError(f'Backup exists: {backup}')
    categories = json.loads((ROOT / 'configs/dataset_categories.json').read_text(encoding='utf-8'))
    prepared, counts, changed = {}, {}, 0
    # Validate every record before writing anything.
    for task in ('detection', 'classification'):
        for split in ('train', 'val', 'test', 'smoke'):
            base = ROOT / 'data' / task
            plain = base / f'{split}_qwen.jsonl'
            variant = base / f'{split}_qwen_categories.jsonl'
            old, expected = rows(plain), rows(variant)
            assert len(old) == len(expected)
            for a, b in zip(old, expected):
                source = '/'.join(Path(a['image']).parts[2:-1])
                allowed = categories[task][source]
                prompt = category_prompt(task, allowed, source)
                answer = json.loads(a['conversations'][1]['value'])
                labels = [o['label'] for o in answer] if task == 'detection' else [answer['label']]
                assert set(labels).issubset(allowed)
                changed += a['conversations'][0]['value'] != prompt
                a['conversations'][0]['value'] = prompt
                assert a == b, f'Unexpected category variant: {task}/{split}/{source}'
            prepared[task, split] = old
            counts[f'{task}/{split}'] = len(old)
    backup.mkdir(parents=True)
    files = [ROOT / 'data' / t / f'{s}_qwen.jsonl' for t, s in prepared]
    files += list(out.glob('*.json')) + [out / 'DATA_REPORT.md']
    files += list((out / 'swift_data').rglob('export_report.json'))
    for f in files:
        dst = backup / f.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
    for (task, split), records in prepared.items():
        target = ROOT / 'data' / task / f'{split}_qwen.jsonl'
        temp = target.with_suffix('.jsonl.tmp')
        with temp.open('w', encoding='utf-8', newline='\n') as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        temp.replace(target)
        assert rows(target) == rows(target.with_name(f'{split}_qwen_categories.jsonl'))
    # Existing SWIFT category exports already contain these prompts. Verify all
    # records and refresh their provenance without rewriting unchanged exports.
    for report_path in (out / 'swift_data').rglob('export_report.json'):
        report = json.loads(report_path.read_text(encoding='utf-8'))
        for key, info in report['files'].items():
            task, split = key.split('/')
            f = report_path.parent / f'{split}_{task}.jsonl'
            exported = rows(f)
            source = prepared[task, split]
            assert len(source) == len(exported)
            for a, b in zip(source, exported):
                assert b['messages'] == [{'role': 'user', 'content': a['conversations'][0]['value']}, {'role': 'assistant', 'content': a['conversations'][1]['value']}]
                assert b['images'] == [str((ROOT / 'data' / task / a['image']).resolve())]
            info.update(path=str(f), source_sha256=digest(ROOT / 'data' / task / f'{split}_qwen_categories.jsonl'), export_sha256=digest(f))
        dump(report_path, report)
    result = {'date': '2026-10-10', 'passed': True, 'counts_per_version': counts, 'updated_plain_conversations': changed, 'both_versions_identical': True, 'images_answers_and_splits_unchanged': True, 'swift_exports_verified': True, 'categories': categories, 'backup': str(backup.relative_to(ROOT)), 'raw_verification': {'root': str(ROOT.parent / 'qwen3.5/Datasets'), 'sources': 'COCO categories; VOC object names; SAFIRE scenario metadata; STURM split paths. Existing configured label aliases applied.', 'chef1': 'Letter is a parent category with zero annotations in train/valid/test; retained the four actual detection classes.'}}
    dump(out / 'category_ranges_report.json', result)
    p = out / 'prompt_variants_report.json'
    report = json.loads(p.read_text(encoding='utf-8'))
    report.update(counts=counts, both_versions_include_categories=True, both_versions_identical=True)
    dump(p, report)
    p = out / 'validation_report.json'
    report = json.loads(p.read_text(encoding='utf-8'))
    report['category_range_validation'] = {'passed': True, 'report': 'category_ranges_report.json'}
    report['train_and_smoke_jsonl_unchanged'] = False
    report['note'] += ' On 2026-10-10 only user prompts in plain JSONL were enriched with category ranges; the earlier unchanged-file check describes the preceding split migration.'
    dump(p, report)
    p = out / 'build_report.json'
    report = json.loads(p.read_text(encoding='utf-8'))
    report['prompt_adjustment'] = {'date': '2026-10-10', 'all_versions_include_dataset_categories': True, 'report': 'category_ranges_report.json'}
    dump(p, report)
    p = out / 'DATA_REPORT.md'
    text = p.read_text(encoding='utf-8')
    text = text.replace('固定 Prompt 与按数据集完整类别列表的 Prompt 共用图像、划分和答案；后者文件名为 *_qwen_categories.jsonl。', '两种文件名（*_qwen.jsonl、*_qwen_categories.jsonl）现均使用数据集完整类别范围提示词，内容一致。')
    text += '\n## 2026-10-10 类别范围补充\n\n- 普通及 categories 版的 train/test/smoke 对话均包含所属数据集的完整候选类别；val 保持为空。\n- 仅更新 human 提示词，图片、答案、划分和样本数量不变。\n- 按原始标注核对类别，保留既有标签别名；ODinW 按子集区分类别范围。chef1 排除没有实际标注的父类别 Letter。\n- 已逐条核验两版本完全一致、答案类别均在范围内，以及现有 SWIFT 导出一致。\n- 详情及备份位置见 category_ranges_report.json。\n'
    p.write_text(text, encoding='utf-8')
    print(json.dumps({'passed': True, 'updated_conversations': changed, 'counts': counts}, indent=2))


if __name__ == '__main__':
    main()

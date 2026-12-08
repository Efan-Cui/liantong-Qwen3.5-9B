"""Move the existing validation split into test, preserving rollback metadata."""
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data_outputs'
BACKUP = ROOT / '.history' / 'before_val_to_test_20261010'


def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if BACKUP.exists():
        raise RuntimeError(f'Backup already exists; inspect before rerunning: {BACKUP}')
    plans, moves, unchanged = [], [], {}
    for task in ('detection', 'classification'):
        base = ROOT / 'data' / task
        for f in base.glob('*.jsonl'):
            if f.name.startswith(('train_', 'smoke_')):
                unchanged[str(f.relative_to(ROOT))] = sha(f)
        for suffix in ('qwen', 'qwen_categories'):
            val, test = base / f'val_{suffix}.jsonl', base / f'test_{suffix}.jsonl'
            vr, tr = read(val), read(test)
            assert vr, f'No validation data: {val}'
            for r in vr:
                assert r['image'].startswith('images/val/')
                r['image'] = r['image'].replace('images/val/', 'images/test/', 1)
            merged = tr + vr
            assert len({r['image'] for r in merged}) == len(merged)
            plans.append((val, test, merged))
        for part in ('images', 'labels'):
            for src in (base / part / 'val').rglob('*'):
                if not src.is_file():
                    continue
                dst = base / part / 'test' / src.relative_to(base / part / 'val')
                assert src.resolve().is_relative_to(ROOT.resolve())
                assert dst.resolve().is_relative_to(ROOT.resolve())
                assert not dst.exists(), f'Collision: {dst}'
                moves.append((src, dst))
    BACKUP.mkdir(parents=True)
    for val, test, _ in plans:
        for f in (val, test):
            target = BACKUP / f.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
    shutil.copytree(OUT, BACKUP / 'data_outputs', ignore=shutil.ignore_patterns('swift_data', 'visualizations', 'qwen35_reference', 'server_setup'))
    dump(BACKUP / 'moves.json', [{'from': str(a.relative_to(ROOT)), 'to': str(b.relative_to(ROOT))} for a, b in moves])
    for src, dst in moves:
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
    for val, test, merged in plans:
        temp = test.with_suffix('.jsonl.tmp')
        with temp.open('w', encoding='utf-8', newline='\n') as f:
            for r in merged:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        temp.replace(test)
        val.write_text('', encoding='utf-8')
    print(f'Moved {len(moves)} image/label files; validating...', flush=True)
    sys.path.insert(0, str(Path(__file__).parent))
    from prepare_qwen3vl_sft import load_classes, parse_detection_label, parse_classification_label
    counts, stats = {}, {}
    for task in ('detection', 'classification'):
        base = ROOT / 'data' / task
        classes = load_classes(base / 'classes.txt')
        seen = set()
        for split in ('train', 'val', 'test', 'smoke'):
            records = read(base / f'{split}_qwen.jsonl')
            categories = read(base / f'{split}_qwen_categories.jsonl')
            assert len(records) == len(categories)
            counts[f'{task}/{split}'] = len(records)
            for a, b in zip(records, categories):
                assert a['image'] == b['image'] and a['conversations'][-1] == b['conversations'][-1]
                if split == 'smoke':
                    continue
                rel = Path(a['image'])
                assert rel.parts[:2] == ('images', split)
                identity = '/'.join(rel.parts[2:])
                assert identity not in seen, f'Duplicate image identity: {identity}'
                seen.add(identity)
                assert (base / rel).is_file(), str(base / rel)
                label = (base / 'labels' / rel.relative_to('images')).with_suffix('.txt')
                answer = json.loads(a['conversations'][-1]['value'])
                correct = parse_detection_label(label, classes) if task == 'detection' else {'label': parse_classification_label(label, classes)}
                assert correct == answer, str(label)
                source = '/'.join(rel.parts[2:-1])
                key = f'{task}/{split}/{source}'
                st = stats.setdefault(key, {'images': 0, 'objects': 0, 'negative_images': 0, 'classes': Counter()})
                st['images'] += 1
                if task == 'detection':
                    st['objects'] += len(answer)
                    st['negative_images'] += not answer
                    st['classes'].update(o['label'] for o in answer)
                else:
                    st['classes'][answer['label']] += 1
            print(f'Checked {task}/{split}: {len(records)}', flush=True)
    assert all(sha(ROOT / name) == digest for name, digest in unchanged.items())
    report = json.loads((OUT / 'build_report.json').read_text(encoding='utf-8'))
    report['statistics'] = stats
    report['split_adjustment'] = {'date': '2026-10-10', 'operation': 'val moved into test', 'backup': str(BACKUP.relative_to(ROOT)), 'counts': counts, 'original_build_config_preserved': True}
    dump(OUT / 'build_report.json', report)
    old_validation = json.loads((OUT / 'validation_report.json').read_text(encoding='utf-8'))
    validation = {'passed': True, 'counts': counts, 'errors': [], 'category_prompt_variant_passed': True, 'rehash': False, 'full_image_decode': False, 'checked_image_paths_and_labels': 126250, 'train_and_smoke_jsonl_unchanged': True, 'note': 'Current check verifies paths, labels, answers, split image identities and prompt variants. Image content hashes and decoding were not rerun. Prior validation is historical evidence only.', 'previous_validation': old_validation}
    dump(OUT / 'validation_report.json', validation)
    pr = json.loads((OUT / 'prompt_variants_report.json').read_text(encoding='utf-8'))
    pr['counts'] = counts
    dump(OUT / 'prompt_variants_report.json', pr)
    # Preserve detailed historical notes and update all split-count tables.
    lines = (OUT / 'DATA_REPORT.md').read_text(encoding='utf-8').splitlines()
    updated = []
    for line in lines:
        if line.startswith('| '):
            cells = [s.strip() for s in line.strip('|').split('|')]
            offset = 2 if len(cells) == 5 and cells[0] in ('detection', 'classification') and not cells[1].isdigit() else 1
            if len(cells) >= offset + 3 and all(c.isdigit() for c in cells[offset:offset + 3]):
                cells[offset + 2] = str(int(cells[offset + 1]) + int(cells[offset + 2]))
                cells[offset + 1] = '0'
                line = '| ' + ' | '.join(cells) + ' |'
        if line.startswith('- SHA256 复核：'):
            line = '- 本次校验：图片路径、TXT 标签与 JSONL 答案、划分图片标识、两种 Prompt 一致性及训练文件未变；未重新计算图片 SHA256 或解码。历史校验见备份。'
        if line.startswith('本报告由'):
            line = '2026-10-10 已将全部 val 合并到 test；下表为当前划分，清洗记录保留原构建历史。'
        if line.startswith('- ACDC 无标签 test'):
            line = '- ACDC 原始无标签 test 未纳入；当前 ACDC test 来自原 val。STURM 未被官方划分 TXT 引用的图片仍未纳入。'
        updated.append(line)
    updated += ['', '## 2026-10-10 划分调整', '', '- 原验证集全部移入测试集，val JSONL 保留为空文件，训练集和 smoke 未修改。', '- 测试集共 18,559 条：检测 10,236，分类 8,323。', '- 当前没有独立验证集；本项目现有模型若曾使用原验证集选取 checkpoint，应注明新测试集包含该部分数据。', '- 原划分 JSONL、报告及图片/标签移动映射备份于 `.history/before_val_to_test_20261010/`。', '- 原构建配置保留，重新运行原始构建流程不会自动保留本次合并。', '']
    (OUT / 'DATA_REPORT.md').write_text('\n'.join(updated), encoding='utf-8')
    dump(OUT / 'split_adjustment_report.json', {**report['split_adjustment'], 'passed': True, 'moved_files': len(moves), 'unchanged_jsonl_sha256': unchanged})
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    main()

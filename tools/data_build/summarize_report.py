"""Produce a readable report from build and validation evidence."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import argparse
from build_datasets import PROJECT


def summarize(root):
    r = json.loads((root/'outputs/build_report.json').read_text(encoding='utf-8'))
    v = json.loads((root/'outputs/validation_report.json').read_text(encoding='utf-8'))
    lines = ['# 数据构建与本地验收结果', '',
             '本报告由 `tools/data_build/summarize_report.py` 根据实际构建与校验记录生成。未启动模型训练。', '',
             '| 任务 | train | val | test |',
             '| --- | ---: | ---: | ---: |']
    for task in ('detection', 'classification'):
        counts = [v['counts'].get(task+'/'+split, 0) for split in ('train','val','test')]
        lines.append('| '+task+' | '+' | '.join(map(str, counts))+' |')
    lines += ['', f'- 入选图片：{r["accepted_images"]:,}。',
              f'- 隔离异常图片：{r["quarantined_images"]}；排除重复、标签冲突及跨集同源记录：{r["excluded_images"]:,}。',
              f'- 额外剔除具有分类标签冲突的唯一图片：{r.get("conflicting_unique_images_removed", 0):,}（已计入排除总数）。',
              f'- 检测类别：{len(r["classes"]["detection"])}；分类类别：{len(r["classes"]["classification"])}。',
              f'- 越界框裁剪日志：{len(r["issues"]):,} 条（含后续隔离/排除样本）。',
              f'- 校验通过：{v["passed"]}；错误：{len(v["errors"])}。',
              f'- 类别 Prompt 版与固定版一致性校验：{v.get("category_prompt_variant_passed", False)}。',
              f'- SHA256 复核：{v["rehash"]}；完整图像解码：{v["full_image_decode"]}。',
              f'- 检测可视化：{v["visualized_images"]} 张，见 `visualizations/`。', '',
              '## 分来源样本数', '', '| 来源 | train | val | test |', '| --- | ---: | ---: | ---: |']
    counts = defaultdict(Counter)
    for key, stat in r['statistics'].items():
        task, split, source = key.split('/', 2)
        counts[source][split] += stat['images']
    for source in sorted(counts):
        lines.append('| '+source+' | '+' | '.join(str(counts[source][s]) for s in ('train','val','test'))+' |')
    lines += ['', '## 排除原因', '', '| 来源 | 原因 | 数量 |', '| --- | --- | ---: |']
    reasons = Counter((x['key'].split('/')[0], x['reason'].split(':')[0]) for x in r['excluded'])
    for (source, reason), count in sorted(reasons.items()):
        lines.append(f'| {source} | {reason} | {count} |')
    lines += ['', '## 来源处理与后续工作', '',
        '- ODinW-13：从 odinw_35 的 13 个压缩包选择一版完整 train/valid/test；不合并 few-shot、mini-val、旧 odinw_eval 或不同图像版本。PascalVOC 无独立 test。',
        '- RefCOCO：本次实验不使用，构建流程不导出、不注册。',
        '- 固定 Prompt 与按数据集完整类别列表的 Prompt 共用图像、划分和答案；后者文件名为 *_qwen_categories.jsonl。',
        '- ACDC 无标签 test 与参考图像、STURM 未被官方划分 TXT 引用的图片不纳入监督训练。',
        '- 同源/重复排除改变了测试子集，指标不可直接冒充完整官方基准结果。',
        '- 待服务器执行：处理器序列长度/截断检查、参数解冻核对、过拟合与真实生成评测。', '',
        '## 类别分布', '', '| 任务 | 类别 | train | val | test |', '| --- | --- | ---: | ---: | ---: |']
    distributions = defaultdict(Counter)
    for key, stat in r['statistics'].items():
        task, split, _ = key.split('/', 2)
        for label, count in stat['classes'].items():
            distributions[task, label][split] += count
    for task, labels in r['classes'].items():
        for label in labels:
            c = distributions[task, label]
            lines.append(f'| {task} | {label} | {c["train"]} | {c["val"]} | {c["test"]} |')
    lines += ['', '检测类别统计按框数量，分类按图片数量。完整原始路径、隔离原因与裁剪坐标见 `build_report.json` 和 `manifest.jsonl`。', '']
    (root/'outputs/DATA_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=PROJECT)
    summarize(parser.parse_args().root)

# Data preparation utilities are grouped in tools/data_build.

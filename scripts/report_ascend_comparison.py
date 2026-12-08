"""Compare completed Data5 runs without loading the models."""

import argparse
import json
import math
from pathlib import Path


TASKS = {
    'detection': ('检测', ('mAP50', 'mAP', 'mAP75')),
    'classification': ('分类', ('accuracy',)),
    'understanding': ('视觉问答', ('qa_accuracy',)),
}
SCOPES = ('overall', 'general', 'specialized')
FULL_COUNTS = {'detection': 7280, 'classification': 10162, 'understanding': 6917}
OPTIMIZATION_FLAGS = {
    'merge_lora', 'ascend_packed', 'ascend_gdn', 'ascend_causal_conv',
    'ascend_dense_mlp', 'ascend_decode_graph',
}
BATCH_SIZE_KEYS = {'batch_size', 'understanding_batch_size'}
QUANT_FLAGS = {'ascend_packed', 'ascend_gdn', 'ascend_causal_conv', 'ascend_decode_graph'}
FP_OPT_FLAGS = (QUANT_FLAGS - {'ascend_packed'}) | {'merge_lora', 'ascend_dense_mlp'}


def read_json(directory, name):
    return json.loads((directory / name).read_text(encoding='utf-8'))


def weight_sizes(config):
    model = config['model']
    base = Path(model['base_model'])
    adapter = Path(model['adapter'])
    index_name = 'model.safetensors.index.json'
    base_files = (sorted(set(read_json(base, index_name)['weight_map'].values()))
                  if (base / index_name).is_file() else ['model.safetensors'])
    adapter_files = sorted(name for name in model['adapter_files_sha256']
                           if name.endswith(('.safetensors', '.bin')))
    if not base_files or not adapter_files:
        raise ValueError(f'Missing weight files for {base} or {adapter}')
    return {
        'base': {name: (base / name).stat().st_size for name in base_files},
        'lora': {name: (adapter / name).stat().st_size for name in adapter_files},
    }


def load_run(directory, expected_flags, require_full):
    config = read_json(directory, 'run.json')
    metrics = read_json(directory, 'metrics.json')
    benchmark = read_json(directory, 'benchmark.json')
    generation = config['generation']
    enabled = {flag for flag in OPTIMIZATION_FLAGS if generation.get(flag, False)}
    if enabled != expected_flags or generation['dtype'] != 'bfloat16':
        raise ValueError(f'{directory}: unexpected BF16/optimization settings: {generation}')
    if (metrics['selected_data_sha256'] != config['selected_data_sha256']
            or metrics['selected_samples'] != metrics['prediction_records']
            or metrics['selected_samples'] != benchmark['overall']['samples']):
        raise ValueError(f'{directory}: incomplete run or inconsistent data fingerprint')
    for task in TASKS:
        count = metrics['tasks'][task]['overall']['samples']
        if count != benchmark['tasks'][task]['samples']:
            raise ValueError(f'{directory}: inconsistent sample count for {task}')
        if require_full and count != FULL_COUNTS[task]:
            raise ValueError(f'{directory}: full Data5 {task} requires {FULL_COUNTS[task]} samples, got {count}')
    if require_full and (config['selection']['split'] != 'test' or config['selection']['limit'] != 0
                         or config['selection']['domain'] != 'all' or config['selection']['sources'] is not None):
        raise ValueError(f'{directory}: expected the unrestricted full Data5 test split')
    for stats in [benchmark['overall'], *benchmark['tasks'].values()]:
        if not math.isfinite(stats['seconds']) or stats['seconds'] <= 0:
            raise ValueError(f'{directory}: expected positive benchmark timings')
    invalid = read_json(directory, 'invalid_predictions.json')
    sizes_file = directory / 'weight_sizes.json'
    if sizes_file.is_file():
        sizes = read_json(directory, sizes_file.name)
    else:
        try:
            sizes = weight_sizes(config)
        except FileNotFoundError:
            if require_full:
                raise
            sizes = None
    wall_file = directory / 'wall_seconds.txt'
    if wall_file.is_file():
        benchmark['overall']['wall_seconds'] = int(wall_file.read_text(encoding='utf-8'))
    return config, metrics, benchmark, len(invalid), sizes


def percent(value, digits):
    return 'N/A' if value is None else f'{value:.{digits}%}'


def format_duration(seconds):
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f'{hours} 小时 {minutes} 分 {secs} 秒'
    if minutes > 0:
        return f'{minutes} 分 {secs} 秒'
    return f'{secs} 秒'


def accuracy_rows(metrics):
    rows = []
    for task, (label, keys) in TASKS.items():
        results = [item['tasks'][task] for item in metrics]
        scopes = [{'overall': result['overall'], **result['by_domain']} for result in results]
        for scope in SCOPES:
            entries = [result[scope] for result in scopes]
            samples = entries[0]['samples']
            if any(entry['samples'] != samples for entry in entries):
                raise ValueError(f'Sample counts differ for {task}/{scope}')
            for key in keys:
                scores = [entry.get(key) for entry in entries]
                score_fp, score_quant = scores[0], scores[-1]
                relative = (score_fp - score_quant) / score_fp if score_fp and score_quant is not None else None
                values = ' | '.join(percent(score, 4) for score in scores)
                rows.append(f'| {label} | {scope} | {samples:,} | {key} | {values} | {percent(relative, 2)} |')
    return rows


def summary_speed_rows(benchmarks):
    rows = []
    overalls = [item['overall'] for item in benchmarks]
    specs = (
        ('样本吞吐', 'samples_per_second', lambda v: f'{v:,.3f} 样本/秒', False),
        ('输出吞吐', 'output_tokens_per_second', lambda v: f'{v:,.3f} tokens/秒', False),
        ('累计推理耗时', 'seconds', lambda v: f'{v:,.2f} 秒（{format_duration(v)}）', True),
        ('测试整轮耗时', 'wall_seconds', lambda v: f'{int(round(v)):,} 秒（{format_duration(v)}）', True),
    )
    for title, key, fmt, lower_is_better in specs:
        values = [entry.get(key) for entry in overalls]
        if all(value is None for value in values):
            continue
        before, after = values[0], values[-1]
        if before and after is not None:
            if lower_is_better:
                ratio = (before - after) / before
                delta = f'缩短 {ratio:.2%}' if ratio >= 0 else f'增加 {-ratio:.2%}'
            else:
                ratio = (after - before) / before
                mult = after / before
                delta = (f'提升 {ratio:.2%}，约 {mult:.2f} 倍' if ratio >= 0
                         else f'下降 {-ratio:.2%}，约 {mult:.2f} 倍')
        else:
            delta = 'N/A'
        cells = ' | '.join('N/A' if value is None else fmt(value) for value in values)
        rows.append(f'| {title} | {cells} | {delta} |')
    return rows


def per_task_speed_table(labels, benchmarks):
    if len(benchmarks) == 2:
        b_label, q_label = labels[0], labels[1]
        lines = [
            f'| 任务 | {b_label}吞吐 | {q_label}吞吐 | 吞吐倍率 | {b_label}累计耗时 | {q_label}累计耗时 |',
            '|---|---:|---:|---:|---:|---:|',
        ]
        for task, (label, _) in TASKS.items():
            b_stats = benchmarks[0]['tasks'][task]
            q_stats = benchmarks[1]['tasks'][task]
            b_sps, q_sps = b_stats['samples_per_second'], q_stats['samples_per_second']
            mult = q_sps / b_sps if b_sps else 0.0
            lines.append(
                f'| {label} | {b_sps:,.3f} 样本/秒 | {q_sps:,.3f} 样本/秒 | {mult:.2f}× | '
                f'{b_stats["seconds"]:,.2f} 秒 | {q_stats["seconds"]:,.2f} 秒 |'
            )
        return lines

    # 3-way comparison fallback: include all groups in a compact per-task table.
    columns = ' | '.join(f'{label}吞吐' for label in labels)
    dur_cols = ' | '.join(f'{label}累计耗时' for label in labels)
    align = '|---:' * len(labels)
    lines = [
        f'| 任务 | {columns} | 量化/基线倍率 | {dur_cols} |',
        f'|---{align}|---:{align}|',
    ]
    for task, (label, _) in TASKS.items():
        entries = [b['tasks'][task] for b in benchmarks]
        sps_cells = ' | '.join(f'{e["samples_per_second"]:,.3f} 样本/秒' for e in entries)
        dur_cells = ' | '.join(f'{e["seconds"]:,.2f} 秒' for e in entries)
        mult = entries[-1]['samples_per_second'] / entries[0]['samples_per_second']
        lines.append(f'| {label} | {sps_cells} | {mult:.2f}× | {dur_cells} |')
    return lines


def detailed_performance_rows(benchmarks):
    rows = []
    labels = {'overall': '全部', **{key: value[0] for key, value in TASKS.items()}}
    stats = [{'overall': item['overall'], **item['tasks']} for item in benchmarks]
    for task, label in labels.items():
        entries = [item[task] for item in stats]
        for title, key, lower_is_better in (
            ('推理吞吐（样本/秒）', 'samples_per_second', False),
            ('输出吞吐（tokens/秒）', 'output_tokens_per_second', False),
            ('累计推理耗时（秒）', 'seconds', True),
            ('整轮耗时（秒）', 'wall_seconds', True),
        ):
            values = [entry.get(key) for entry in entries]
            if all(value is None for value in values):
                continue
            before, after = values[0], values[-1]
            improvement = ((before - after if lower_is_better else after - before) / before
                           if before and after is not None else None)
            cells = ' | '.join('N/A' if value is None else f'{value:,.3f}' for value in values)
            rows.append(f'| {label} | {entries[0]["samples"]:,} | {title} | {cells} | '
                        f'{percent(improvement, 2)} |')
    return rows


def compression_rows(labels, sizes):
    def totals(size):
        if size is None:
            return None, None
        base, lora = (sum(size[key].values()) for key in ('base', 'lora'))
        if min(base, lora) <= 0:
            raise ValueError('Expected nonempty base and LoRA weight files')
        return base, lora

    entries = [totals(size) for size in sizes]
    baseline = sum(entries[0]) if sizes[0] is not None else None
    rows = []
    for label, (base, lora) in zip(labels, entries):
        if base is None:
            rows.append(f'| {label} | N/A | N/A | N/A | N/A | N/A | N/A |')
            continue
        total = base + lora
        ratio = f'{1 - total / baseline:.2%}' if baseline is not None else 'N/A'
        multiple = f'{baseline / total:.3f}×' if baseline is not None else 'N/A'
        rows.append(f'| {label} | {base:,} | {lora:,} | {total:,} | {total / 2**30:.3f} | {ratio} | {multiple} |')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='Directory containing baseline (fp-unoptimized/ and/or fp-opt/) '
                                                 'and quant-opt/ (or the historical quant-optimized/)')
    parser.add_argument('--require-full', action='store_true', help='Require every sample in the full Data5 test split')
    parser.add_argument('--require-optimized-fp', action='store_true', help='Require an fp-opt/ run')
    parser.add_argument('--baseline', choices=('auto', 'fp-unoptimized', 'fp-opt'), default='auto',
                        help='Select baseline run when summarizing a directory (default: auto)')
    parser.add_argument('--allow-different-batch-size', action='store_true',
                        help='Allow comparing runs with different batch_size / understanding_batch_size '
                             '(e.g. per-model fastest 32G HBM batch sizes)')
    parser.add_argument('--record-weights', action='store_true', help='Record weight file sizes for a single run directory')
    args = parser.parse_args()
    root = args.run_dir
    if args.record_weights:
        sizes = weight_sizes(read_json(root, 'run.json'))
        (root / 'weight_sizes.json').write_text(json.dumps(sizes, indent=2) + '\n', encoding='utf-8')
        return
    quant_dir = root / 'quant-opt'
    if not quant_dir.is_dir():
        quant_dir = root / 'quant-optimized'

    has_fp_unopt = (root / 'fp-unoptimized').is_dir()
    has_fp_opt = (root / 'fp-opt').is_dir()
    profiles = []
    if args.baseline == 'fp-opt':
        profiles.append((root / 'fp-opt', 'BF16 + LoRA（优化）', FP_OPT_FLAGS))
    elif args.baseline == 'fp-unoptimized' or has_fp_unopt:
        profiles.append((root / 'fp-unoptimized', '未优化 BF16 + LoRA', set()))
        if args.require_optimized_fp or has_fp_opt:
            profiles.append((root / 'fp-opt', 'BF16 + LoRA（优化）', FP_OPT_FLAGS))
    elif has_fp_opt:
        profiles.append((root / 'fp-opt', 'BF16 + LoRA（优化）', FP_OPT_FLAGS))
    else:
        raise FileNotFoundError(f'No fp-unoptimized/ or fp-opt/ baseline directory found in {root}')
    profiles.append((quant_dir, 'AWQ + GPTQ（优化量化）', QUANT_FLAGS))

    configs, metrics, benchmarks, invalid, sizes = zip(*(load_run(path, flags, args.require_full)
                                                       for path, _, flags in profiles))
    fp_config, fp = configs[0], metrics[0]

    ignored_keys = set(OPTIMIZATION_FLAGS)
    if args.allow_different_batch_size:
        ignored_keys |= BATCH_SIZE_KEYS

    def settings(config):
        return {key: value for key, value in config['generation'].items() if key not in ignored_keys}

    protocol_keys = ('selected_data_sha256', 'selection', 'enable_thinking', 'confidence_percent', 'benchmark')
    for config, report in zip(configs[1:], metrics[1:]):
        if (any(fp_config[key] != config[key] for key in protocol_keys)
                or settings(fp_config) != settings(config)
                or fp['metric_protocol'] != report['metric_protocol']):
            raise ValueError('The sample fingerprint, generation settings, or evaluation protocol differs between runs')
    if len(profiles) == 3:
        sizes_differ = None not in sizes[:2] and sizes[1] != sizes[0]
        if configs[1]['model'] != fp_config['model'] or sizes_differ:
            raise ValueError('The two BF16 runs must use the same base model and LoRA weight files')

    labels = [label for _, label, _ in profiles]
    columns = ' | '.join(labels)
    alignment = '|---:' * len(labels)
    invalid_note = '，'.join(f'{label} {count} 条' for label, count in zip(labels, invalid))

    batch_pairs = {(c['generation']['batch_size'], c['generation']['understanding_batch_size']) for c in configs}
    if len(batch_pairs) == 1:
        bs, qa_bs = next(iter(batch_pairs))
        batch_note = f'检测与分类 batch 为 **{bs}**，视觉问答 batch 为 **{qa_bs}**。'
    else:
        parts = [f'{label}（检测/分类 batch **{c["generation"]["batch_size"]}**，'
                 f'视觉问答 batch **{c["generation"]["understanding_batch_size"]}**）'
                 for label, c in zip(labels, configs)]
        batch_note = '各组按目标显存独立取最优批量：' + '；'.join(parts) + '。'

    total_samples = fp['selected_samples']
    heading = ('# Data5 全量部署对比' if fp_config['selection']['limit'] == 0
               else f'# Data5 {total_samples:,} 条固定子集部署对比')

    lines = [
        heading, '',
        f'同一套 Data5 `test` 样本共 **{total_samples:,} 条**'
        f'（检测 {fp["tasks"]["detection"]["overall"]["samples"]:,} 条、'
        f'分类 {fp["tasks"]["classification"]["overall"]["samples"]:,} 条、'
        f'视觉问答 {fp["tasks"]["understanding"]["overall"]["samples"]:,} 条）。'
        f'{batch_note}', '',
        f'样本指纹 `{fp["selected_data_sha256"]}`。', '',
        '## 精度对比', '',
        f'| 任务 | 范围 | 样本数 | 指标 | {columns} | 相对精度损失 |',
        f'|---|---|---:|---{alignment}|---:|',
        *accuracy_rows(metrics), '',
        '相对精度损失为 `(BF16 分数 − 量化分数) ÷ BF16 分数`。负值表示量化组在该项得分更高。'
        f'各组无效预测为 {invalid_note}，按原评测口径计入。', '',
        '## 推理速度对比', '',
        f'| 推理指标 | {columns} | 提升或缩短 |',
        f'|---{alignment}|---|',
        *summary_speed_rows(benchmarks), '',
        '累计推理耗时是各任务预热后推理批次耗时之和，整轮耗时另包含模型加载、预热、评分及结果处理。', '',
        *per_task_speed_table(labels, benchmarks), '',
        '## 部署权重压缩率', '',
        '| 模型 | 基座（字节） | LoRA（字节） | 合计（字节） | 合计（GiB） | 权重压缩率 | 压缩倍数 |',
        '|---|---:|---:|---:|---:|---:|---:|',
        *compression_rows(labels, sizes), '',
        '权重压缩率按 `1 − 该组权重字节数 ÷ BF16 权重字节数` 计算，压缩倍数为其原权重与该组权重的体积比。'
        '统计基座 shard 和 LoRA 权重文件。优化 BF16 的 LoRA 合并在内存中执行。', '',
        '## 分任务详细性能指标', '',
        f'| 任务 | 样本数 | 指标 | {columns} | 量化相对改善幅度 |',
        f'|---|---:|---{alignment}|---:|',
        *detailed_performance_rows(benchmarks), '',
        '吞吐按相对增幅报告，耗时按相对降幅报告。每项任务先预热一批。累计推理耗时覆盖输入预处理、生成、'
        '输出解码和设备同步。模型加载、预热、结果文件写入和评分在这项计时之外。', '',
        ' · '.join(f'[{label} 原始精度]({path.name}/metrics.json) · [{label} 原始计时]({path.name}/benchmark.json)'
                   for path, label, _ in profiles), '',
    ]
    output = root / 'COMPARISON.md'
    output.write_text('\n'.join(lines), encoding='utf-8')
    print(output.resolve())


if __name__ == '__main__':
    main()

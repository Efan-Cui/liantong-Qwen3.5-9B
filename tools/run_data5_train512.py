"""Test QA-oriented quantization using the original 512 Data5 training rows."""

import argparse
from collections import Counter
import fcntl
from pathlib import Path

from evaluation_data import PROJECT, file_hash, fingerprint
from evaluation_understanding import domain, load_samples
from prepare_data5_calibration import CALIBRATION_SIZE, DATA_ROOT, DEFAULT_CALIBRATION, key, validate
from run_requantization_suite import (
    ADAPTER, BASE, DEFAULT_OUTPUT, Suite, adapter_hashes, read_json, selection, write_json, write_text,
)


REFERENCE = PROJECT.parent / (
    'qwen_lora_layers_understanding_project/outputs/'
    'eval-langlast0-visionlast27-aligner-data_new_4-4ep-clas_det/'
    'checkpoint-18396-data5new-all/metrics.json'
)
OUTPUT = DEFAULT_OUTPUT.with_name('requant_checkpoint18396_data5_train512_qa')
CANDIDATES = ('qa-g64',)
TASK = 'understanding'


def acceptance(reference, scores, original_bytes, weight_bytes):
    metrics = []
    for scope, values in reference[TASK].items():
        for metric, fp in values.items():
            score = scores[TASK][scope][metric]
            drop = (fp - score) / fp if fp and score is not None else None
            metrics.append({'task': TASK, 'scope': scope, 'metric': metric, 'fp': fp,
                            'score': score, 'relative_drop': drop})
    overall = [row for row in metrics if row['scope'] == 'overall']
    size_ok = weight_bytes * 10 <= original_bytes * 3
    quality_ok = all(row['relative_drop'] is not None and row['relative_drop'] <= 0.05 for row in overall)
    return {'weight_bytes': weight_bytes, 'compression': 1 - weight_bytes / original_bytes,
            'size_ok': size_ok, 'overall_quality_ok': quality_ok, 'passed': size_ok and quality_ok,
            'metrics': metrics}


def render_report(path, results):
    lines = ['# Data5 Train512 quantization', '',
             'Relative drop = (FP score − candidate score) / FP score.', '',
             '| Method | Compression | Task | Scope | Metric | FP | Score | Relative drop |',
             '| --- | ---: | --- | --- | --- | ---: | ---: | ---: |']
    for name, result in results.items():
        for row in result['metrics']:
            fp, score, drop = ('—' if row[k] is None else f'{row[k]:.2%}'
                               for k in ('fp', 'score', 'relative_drop'))
            lines.append(f"| {name} | {result['compression']:.2%} | {row['task']} | {row['scope']} | "
                         f"{row['metric']} | {fp} | {score} | {drop} |")
    write_text(path, '\n'.join(lines) + '\n')


def run(suite, candidate):
    manifest = validate(DATA_ROOT, DEFAULT_CALIBRATION)
    if manifest['samples'] != CALIBRATION_SIZE:
        raise ValueError('Expected the original 512 train-only calibration rows')
    samples = load_samples(PROJECT, **selection(0))
    data_id = fingerprint(samples)
    qa_samples = [row for row in samples if row['task'] == TASK]
    qa_data_id = fingerprint(qa_samples)
    suite.data_ids = {0: qa_data_id}
    suite.counts = {0: Counter(key(TASK, domain(row['source'])) for row in qa_samples)}
    reference = read_json(REFERENCE)
    if (reference['selected_data_sha256'] != data_id or reference['selected_samples'] != len(samples)
            or reference['prediction_records'] != len(samples)
            or reference['tasks'][TASK]['overall']['samples'] != len(qa_samples)):
        raise ValueError('FP scores do not match the full Data5 test selection')
    source_weights = sum(p.stat().st_size for p in BASE.glob('*.safetensors'))
    original_bytes = source_weights + (ADAPTER / 'adapter_model.safetensors').stat().st_size
    suite.log(f'Validated 512 training rows and FP baseline for {len(qa_samples)} QA test samples')

    baseline_model = DEFAULT_OUTPUT / 'models/awq_gptq_mixed'
    baseline_report = read_json(baseline_model / 'quantization_report.json')
    if (baseline_report['calibration_sha256'] != manifest['calibration_sha256']
            or baseline_report['calibration_samples'] != CALIBRATION_SIZE
            or baseline_report.get('holdout_sha256') is not None):
        raise ValueError('Original mixed quantization uses a different calibration set')
    baseline_metrics = read_json(DEFAULT_OUTPUT / 'eval/awq_gptq_mixed' / DATA_ROOT.name / 'metrics.json')
    if (baseline_metrics['selected_data_sha256'] != data_id
            or baseline_metrics['prediction_records'] != len(samples)
            or baseline_metrics['tasks'][TASK]['overall']['samples'] != len(qa_samples)):
        raise ValueError('Original mixed quantization scores do not match the full Data5 test selection')
    baseline = baseline_metrics['primary_metrics']
    results = {'awq-gptq-mixed': acceptance(reference['primary_metrics'], baseline,
                                            original_bytes, baseline_report['quantized_weight_bytes'])}

    def save_results():
        write_json(suite.output / 'comparison_understanding.json', {
            'fp_reference': str(REFERENCE), 'fp_reference_sha256': file_hash(REFERENCE),
            'fp_full_evaluation_sha256': data_id, 'evaluation_sha256': qa_data_id,
            'evaluation_task': TASK, 'evaluation_samples': len(qa_samples),
            'calibration_sha256': manifest['calibration_sha256'],
            'calibration_samples': CALIBRATION_SIZE, 'original_weight_bytes': original_bytes,
            'minimum_compression': 0.70, 'maximum_overall_relative_drop': 0.05, 'results': results,
        })
        render_report(suite.output / 'comparison_understanding.md', results)

    save_results()
    model = suite.output / 'model'
    report_path = model / 'quantization_report.json'
    if not report_path.exists():
        suite.run('qa-g64.quantize', 'tools/quantize_qwen35_awq.py', [
            '--model', BASE, '--adapter', ADAPTER, '--calibration-dir', DEFAULT_CALIBRATION,
            '--profile', 'awq_gptq', '--weight-layout', candidate, '--limit', CALIBRATION_SIZE,
            '--output-dir', model,
        ])
    report = read_json(report_path)
    base, adapter = model / 'base', model / 'adapter'
    measured_bytes = sum(p.stat().st_size for p in base.glob('*.safetensors'))
    measured_bytes += (adapter / 'adapter_model.safetensors').stat().st_size
    if (report['weight_layout'] != candidate or report['profile'] != 'awq_gptq'
            or report['calibration_sha256'] != manifest['calibration_sha256']
            or report['calibration_samples'] != CALIBRATION_SIZE or report.get('holdout_sha256') is not None
            or report['adapter_source_sha256'] != adapter_hashes(ADAPTER)
            or report['original_weight_bytes'] != original_bytes or report['quantized_weight_bytes'] != measured_bytes
            or measured_bytes * 10 > original_bytes * 3 or report['gptq_matrices'] != 358):
        raise ValueError(f'Incompatible quantization result: {report_path}')
    scores = suite.evaluate(candidate + '.understanding.eval', base, adapter,
                            suite.output / 'eval_understanding', task=TASK)
    result = acceptance(reference['primary_metrics'], scores, original_bytes, measured_bytes)
    results[candidate] = result
    save_results()
    suite.log(f'{candidate} compression: {result["compression"]:.3%}; passed: {result["passed"]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', choices=CANDIDATES, default=CANDIDATES[0])
    parser.add_argument('--output-root', type=Path)
    args = parser.parse_args()
    default = OUTPUT
    output = (args.output_root or default).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'suite.lock').open('a') as lock, (DEFAULT_OUTPUT / 'suite.lock').open('a') as gpu_lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(gpu_lock, fcntl.LOCK_EX)
        run(Suite(output), args.candidate)

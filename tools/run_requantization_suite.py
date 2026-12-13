"""Requantize checkpoint-18396 and evaluate all three tasks on Data5."""

import argparse
from collections import Counter
import fcntl
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

from evaluation_data import PROJECT, file_hash, fingerprint
from evaluation_understanding import DOMAINS, TASKS, domain, load_samples
from prepare_data5_calibration import CALIBRATION_SIZE, DATA_ROOT, DEFAULT_CALIBRATION, key, prepare, validate


DATA = Path(os.getenv('QUANT_DATA_ROOT', '/data/quant'))
BASE = DATA / 'fp_model/Qwen3.5-9B'
ADAPTER = DATA / 'fp_model/checkpoint-18396'
DEFAULT_OUTPUT = DATA / 'output/requant_checkpoint18396_data5'
PROFILES = {
    'qa-g64': ('awq_gptq', 'qa-g64'),
}
SUITE_SCRIPT = 'tools/run_requantization_suite.py'
PRE_REORDER_SUITE_SHA256 = 'a4fbd17f81150283f07fe2e3101536663faeaf30b60fa889b154a5c972d5df2d'
PRE_QA_SUITE_SHA256 = '49f4eabbd0c64ba659df16c21a441619f5f2a4e87b6a77a8f23c0d628c3e4a05'
PRE_QA_QUANTIZER_SHA256 = '9c889865a92566c9d750cc8c103df3add04141f51aa2ac71ce36b992ad54f810'
QA256_SUITE_SHA256 = '5ebfd24b4bb9ff3cb6944014931ec1cd3e406bced7475baed6f3992145c8eaef'
QA256_QUANTIZER_SHA256 = 'e39257d4c54fe0defa44f8c325e4f510e77499dc637e3231da16cc384c8f8e72'
GENERATION = {'device': 'cuda:0', 'dtype': 'bfloat16', 'attention': 'sdpa', 'min_pixels': 16384,
              'max_pixels': 458752, 'batch_size': 16, 'merge_lora': True,
              'detection_max_new_tokens': 4096, 'classification_max_new_tokens': 128,
              'understanding_max_new_tokens': 128, 'understanding_batch_size': 2}


def selection(limit, data_root=DATA_ROOT):
    return {'tasks': list(TASKS), 'split': 'test', 'prompt_version': 'categories', 'limit': limit,
            'sources': None, 'domain': 'all', 'data_root': str(data_root)}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_text(path, value):
    temporary = path.with_name(f'.{path.name}.tmp')
    temporary.write_text(value, encoding='utf-8')
    temporary.replace(path)


def write_json(path, value):
    write_text(path, json.dumps(value, indent=2, sort_keys=True) + '\n')


def adapter_hashes(path):
    return {name: file_hash(path / name) for name in ('adapter_config.json', 'adapter_model.safetensors')}


class Suite:
    def __init__(self, output):
        self.output = output
        self.calibration = DEFAULT_CALIBRATION
        self.logs = output / 'logs'
        self.logs.mkdir(exist_ok=True)
        self.env = dict(os.environ)
        self.env.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')

    def log(self, message):
        line = f'[{datetime.now().astimezone().isoformat(timespec="seconds")}] {message}'
        print(line, flush=True)
        with (self.logs / 'suite.log').open('a', encoding='utf-8') as log:
            print(line, file=log)

    def run(self, job, script, args):
        log_path = self.logs / f'{job}.log'
        self.log(f'Starting {job}: {log_path}')
        with log_path.open('a', encoding='utf-8') as log:
            command = [sys.executable, '-Bu', str(PROJECT / script), *map(str, args)]
            print(command, file=log, flush=True)
            subprocess.run(command, cwd=PROJECT, env=self.env, stdout=log, stderr=subprocess.STDOUT, check=True)
        self.log(f'Finished {job}')

    def preflight(self):
        if self.calibration.exists():
            manifest = validate(DATA_ROOT, self.calibration)
        else:
            manifest = prepare(DATA_ROOT, self.calibration)
        self.calibration_sha256 = manifest['calibration_sha256']
        self.adapter_sha256 = adapter_hashes(ADAPTER)
        self.data_ids, self.counts = {}, {}
        for limit in (0, 2):
            samples = load_samples(PROJECT, **selection(limit))
            self.data_ids[limit] = fingerprint(samples)
            self.counts[limit] = Counter(key(s['task'], domain(s['source'])) for s in samples)
        if self.counts[0] != Counter(manifest['test_counts']):
            raise ValueError('Evaluation selection differs from the Data5 calibration reference counts')

        shards = sorted(BASE.glob('*.safetensors'))
        if not shards:
            raise ValueError(f'No base weights in {BASE}')
        self.base_bytes = sum(path.stat().st_size for path in shards) + (ADAPTER / 'adapter_model.safetensors').stat().st_size
        code_paths = (SUITE_SCRIPT, 'tools/prepare_data5_calibration.py', 'tools/prepare_awq_calibration.py',
                      'tools/quantize_qwen35_awq.py', 'tools/evaluation_data.py', 'tools/data_selection.py',
                      'tools/qwen35_config.py', 'evaluation/evaluate_lora.py', 'evaluation/evaluate_predictions.py',
                      'evaluation/inference_protocol.py', 'tools/evaluation_understanding.py',
                      'evaluation/evaluation_report.py', 'evaluation/understanding_metrics.py')
        code_paths += tuple(str(path.relative_to(PROJECT)) for path in sorted(
            (PROJECT / 'quant_deploy').rglob('*.py')
        ) if 'inference' not in path.parts and 'optimization' not in path.parts)
        identity = {'base': str(BASE), 'adapter': str(ADAPTER), 'adapter_sha256': self.adapter_sha256,
                    'base_sha256': {path.name: file_hash(path) for path in [BASE / 'config.json', *shards]},
                    'generation': GENERATION, 'max_dets': 100, 'calibration_sha256': self.calibration_sha256,
                    'test_sha256': {DATA_ROOT.name: self.data_ids[0]},
                    'profiles': {name: list(profile) for name, profile in PROFILES.items()},
                    'code_sha256': {path: file_hash(PROJECT / path) for path in code_paths}}
        path = self.output / 'suite_config.json'
        previous = read_json(path) if path.exists() else None
        # Older runners used the identical recipe for the train-only suite.
        compatible = [{**identity, 'code_sha256': {
            **identity['code_sha256'], SUITE_SCRIPT: legacy,
            'tools/quantize_qwen35_awq.py': quantizer}}
            for legacy, quantizer in (
                (PRE_REORDER_SUITE_SHA256, PRE_QA_QUANTIZER_SHA256),
                (PRE_QA_SUITE_SHA256, PRE_QA_QUANTIZER_SHA256),
                (QA256_SUITE_SHA256, QA256_QUANTIZER_SHA256),
            )]
        if previous is not None and previous not in (identity, *compatible):
            raise ValueError(f'Suite inputs changed; choose a new output root instead of reusing {path}')
        if previous != identity:
            write_json(path, identity)
        self.log('Validated calibration, evaluation fingerprints and model identity')

    def quantize(self, job, profile, layout, limit, model_dir, *, holdout_sha256=None):
        report_path = model_dir / 'quantization_report.json'
        if not report_path.exists():
            self.run(job, 'tools/quantize_qwen35_awq.py', [
                '--model', BASE, '--adapter', ADAPTER, '--calibration-dir', self.calibration,
                '--profile', profile, '--weight-layout', layout, '--limit', limit, '--output-dir', model_dir,
                *(['--allow-test-calibration'] if holdout_sha256 else [])])
        report = read_json(report_path)
        counts = {'4': 225, '8': 143}
        if (report['profile'] != profile or report['weight_layout'] != layout
                or report['source'] != str(BASE) or report['adapter_source'] != str(ADAPTER)
                or report['adapter_source_sha256'] != self.adapter_sha256
                or report['calibration_samples'] != limit or report['calibration_sha256'] != self.calibration_sha256
                or report.get('holdout_sha256') != holdout_sha256
                or report['matrices_by_bits'] != counts or report['awq_scale_groups'] != 96
                or (profile == 'awq_gptq' and report['gptq_matrices'] != 358)
                or not (model_dir / 'base/config.json').is_file()
                or not (model_dir / 'adapter/adapter_model.safetensors').is_file()):
            raise ValueError(f'Invalid or incompatible quantization report: {report_path}')
        return report

    def evaluate(self, job, base, adapter, result_dir, limit=0, *, data_root=DATA_ROOT,
                 task='all'):
        tasks = TASKS if task == 'all' else (task,)
        metrics_path = result_dir / 'metrics.json'
        run_path = result_dir / 'run.json'
        if not metrics_path.exists():
            resume = ['--resume'] if run_path.exists() else []
            allow_relocated = ['--allow-base-model-path-change'] if adapter == ADAPTER else []
            self.run(job, 'evaluation/evaluate_lora.py', [
                '--model', base, '--adapter', adapter, '--data-root', data_root, '--output-dir', result_dir,
                '--task', task, '--domain', 'all', '--split', 'test', '--prompt-version', 'categories', '--limit', limit,
                '--batch-size', 16, '--dtype', 'bfloat16', '--attention', 'sdpa', '--merge-lora',
                '--min-pixels', 16384, '--max-pixels', 458752, '--no-enable-thinking',
                '--detection-max-new-tokens', 4096, '--classification-max-new-tokens', 128,
                '--understanding-max-new-tokens', 128, '--understanding-batch-size', 2, '--max-dets', 100,
                *allow_relocated, *resume, '--execute'])
        metrics, run = read_json(metrics_path), read_json(run_path)
        selected = self.data_ids[limit]
        counts = self.counts[limit]
        if (metrics['selected_samples'] != sum(counts.values()) or metrics['prediction_records'] != sum(counts.values())
                or set(metrics['tasks']) != set(tasks)
                or any(metrics['tasks'][task]['by_domain'][scope]['samples'] != counts[key(task, scope)]
                       for task in tasks for scope in DOMAINS)
                or metrics['selected_data_sha256'] != selected or run['selected_data_sha256'] != selected
                or metrics['metric_protocol']['max_dets'] != 100
                or run['generation'] != GENERATION
                or run['selection'] != {**selection(limit, data_root), 'tasks': list(tasks)} or run['enable_thinking']
                or run['model']['base_model'] != str(base) or run['model']['adapter'] != str(adapter)
                or run['model']['adapter_files_sha256'] != adapter_hashes(adapter)):
            raise ValueError(f'Incomplete or incompatible evaluation: {metrics_path}')
        return {task: metrics['primary_metrics'][task] for task in tasks}

    def summarize(self, results):
        write_json(self.output / 'comparison.json', {'results': {DATA_ROOT.name: results}})
        table = ['# Checkpoint-18396 requantization', '',
                 'Scores are percentages; parenthetical differences are percentage points vs the new BF16 baseline.', '',
                 '| Method | Weight GiB | Task | Scope | Metric | Score |',
                 '| --- | ---: | --- | --- | --- | ---: |']
        for method, cell in results.items():
            for task in TASKS:
                for scope, scores in cell[task].items():
                    for metric, score in scores.items():
                        baseline = results['bf16'][task][scope][metric]
                        value = 'N/A' if score is None else f'{score*100:.2f}%'
                        if method != 'bf16' and score is not None and baseline is not None:
                            value += f' ({(score-baseline)*100:+.2f})'
                        table.append(f'| {method} | {cell["weight_bytes"]/2**30:.3f} | {task} | {scope} | {metric} | {value} |')
        write_text(self.output / 'comparison.md', '\n'.join(table) + '\n')

    def quantize_and_evaluate(self, name, profile, layout):
        model = self.output / 'models' / name
        report = self.quantize(f'{name}.quantize', profile, layout, CALIBRATION_SIZE, model)
        dataset = DATA_ROOT.name
        scores = self.evaluate(f'{name}.{dataset}', model / 'base', model / 'adapter',
                               self.output / 'eval' / name / dataset)
        return {**scores, 'weight_bytes': report['quantized_weight_bytes']}

    def execute(self):
        self.preflight()
        dataset = DATA_ROOT.name
        first, *remaining = PROFILES
        self.log('Experiment order: ' + ', '.join((f'{first} quantization and evaluation', 'bf16 evaluation',
                                                   *remaining)))
        results = {first: self.quantize_and_evaluate(first, *PROFILES[first])}
        scores = self.evaluate(f'bf16.{dataset}', BASE, ADAPTER, self.output / 'eval/bf16' / dataset)
        results['bf16'] = {**scores, 'weight_bytes': self.base_bytes}
        for name in remaining:
            results[name] = self.quantize_and_evaluate(name, *PROFILES[name])
        self.summarize(results)
        self.log(f'All evaluations completed: {self.output / "comparison.md"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path,
                        default=DEFAULT_OUTPUT.with_name(f'{DEFAULT_OUTPUT.name}_qa_g64'))
    args = parser.parse_args()
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'suite.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        suite = Suite(output)
        try:
            suite.execute()
        except Exception as exc:
            suite.log(f'Suite failed: {exc}')
            raise


if __name__ == '__main__':
    main()

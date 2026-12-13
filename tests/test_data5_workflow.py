import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / folder) for folder in ('tools', 'evaluation')]
from quant_deploy.quantization import prepare as calibration
from evaluation_report import evaluate
from evaluation_understanding import user_messages
from run_data5_qa_calibration import qa_subset


class Data5WorkflowTests(unittest.TestCase):
    def test_qa_subset_is_nested_stratified_and_reproducible(self):
        records = [{'id': f'{source}:{i}', 'source': source}
                   for source, n in (('A', 10), ('B', 6)) for i in range(n)]
        picked, quotas = qa_subset(records, 8)
        self.assertEqual(quotas, {'A': 5, 'B': 3})
        self.assertEqual(picked, qa_subset(list(reversed(records)), 8)[0])
        self.assertTrue(picked <= {r['id'] for r in records})
        self.assertEqual({s: sum(i.startswith(s + ':') for i in picked) for s in quotas}, quotas)

    def rows(self, root, task, split, source, samples):
        task_dir = root / task
        task_dir.mkdir(parents=True, exist_ok=True)
        with (task_dir / f'{split}_qwen_categories.jsonl').open('a', encoding='utf-8') as manifest:
            for names, payloads in samples:
                images = [f'images/{split}/{source}/{name}.png' for name in names]
                for image, payload in zip(images, payloads):
                    path = task_dir / image
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(payload)
                prompt = 'Compare ' + ' with '.join(['<image>'] * len(images))
                row = {'image': images if len(images) > 1 else images[0],
                       'conversations': [{'from': 'human', 'value': prompt}, {'from': 'gpt', 'value': '2'}]}
                print(json.dumps(row), file=manifest)

    def test_train_only_balanced_calibration_excludes_all_test_tasks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data5'
            output = Path(tmp) / 'output'
            self.rows(root, 'understanding', 'test', 'General_QA', [(['q1', 'q2'], [b'qa1', b'qa2'])])
            for task in ('detection', 'classification'):
                self.rows(root, task, 'test', 'special', [(['test'], [(task+'test').encode()])])
                self.rows(root, task, 'train', 'special', [
                    (['train'], [(task+'train').encode()]),
                    (['qa-copy'], [b'qa2']),
                    (['test'], [(task+'same-path').encode()]),
                ])
                self.rows(root, task, 'train', 'General_source', [(['general'], [(task+'general').encode()])])
            _, test_counts, quotas, _, _ = calibration.plan(root)
            self.assertEqual(quotas, {'detection/specialized': 256, 'classification/specialized': 256})
            self.assertEqual(test_counts['understanding/general'], 1)
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, 'specialized train candidates'):
                    calibration.prepare(root, output)
                self.assertFalse(output.exists())
                with patch.object(calibration, 'CALIBRATION_SIZE', 2):
                    manifest = calibration.prepare(root, output)
                    self.assertEqual(manifest, calibration.prepare(root, Path(tmp) / 'repeat'))
                    self.assertEqual(manifest, calibration.validate(root, output))
                    rows = list(calibration.read_jsonl(output / 'calibration.jsonl'))
                    self.assertEqual([row['task'] for row in rows], ['detection', 'classification'])
                    self.assertEqual([Path(row['image']).name for row in rows], ['train.png', 'train.png'])
                    (root / 'understanding/images/test/General_QA/q2.png').write_bytes(b'detectiontrain')
                    with self.assertRaisesRegex(ValueError, 'Duplicate or changed calibration image'):
                        calibration.validate(root, output)

    def test_multimodal_evaluation_prompt_order(self):
        question = {'task': 'understanding', 'prompt': 'Compare <image> with <image>',
                    'image': 'a.png', 'images': ['a.png', 'b.png']}
        content = user_messages(question, PROJECT)[0]['content']
        self.assertEqual([part['type'] for part in content], ['text', 'image', 'text', 'image'])
        self.assertEqual([Path(part['image']).name for part in content if part['type'] == 'image'],
                         ['a.png', 'b.png'])

    def test_report_pools_domains_and_preserves_null(self):
        cls = {'task': 'classification', 'classes': ['car', 'bus'], 'target': '{"label":"car"}'}
        qa = {'task': 'understanding', 'source': 'General_QA', 'group': 'example',
              'task_type': 'mcq', 'references': ['A', 'Ｂ,Ｃ']}
        samples = [dict(cls, id='1', source='General_cls'), dict(cls, id='2', source='special'),
                   dict(qa, id='3'), dict(qa, id='4', task_type='number', references=[2])]
        predictions = [{'id': '1', 'text': '{"label":"car"}'}, {'id': '2', 'text': '{"label":"bus"}'},
                       {'id': '3', 'text': 'C, B'}]
        report, failures = evaluate(samples, predictions)
        primary = report['primary_metrics']
        self.assertEqual(primary['classification'], {
            'overall': {'accuracy': .5}, 'general': {'accuracy': 1}, 'specialized': {'accuracy': 0}})
        self.assertEqual(primary['understanding'], {
            'overall': {'qa_accuracy': .5}, 'general': {'qa_accuracy': .5}, 'specialized': {'qa_accuracy': None}})
        self.assertEqual(failures, [{'id': '4', 'error': 'missing_prediction'}])

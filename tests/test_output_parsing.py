import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation'))
from evaluate_predictions import assess, evaluate, match_counts
from inference_protocol import parse_prediction
from audit_detection_outputs import recover


class OutputParsingTests(unittest.TestCase):
    def sample(self, task='classification', index=0):
        target = {'label': 'Level2'} if task == 'classification' else [{'label': 'car', 'bbox_2d': [10, 20, 100, 200]}]
        return {'id': str(index), 'task': task, 'source': 'example',
                'classes': ['Level1', 'Level2'] if task == 'classification' else ['car'],
                'target': json.dumps(target), 'width': 100, 'height': 100}

    def test_classification_entrypoint_and_denominator(self):
        samples = [self.sample(index=i) for i in range(4)]
        predictions = [{'id': '0', 'text': '{"label":"Level2"}'},
                       {'id': '1', 'text': '```json\n{"label":"Level2"}\n```'},
                       {'id': '2', 'text': '```json\n{"label":"Level1"}\n```'}]
        report, failures = evaluate(samples, predictions)
        metrics = report['tasks']['classification']['overall']
        self.assertEqual(metrics['accuracy'], .5)
        self.assertEqual(metrics['protocol_valid_rate'], .75)
        self.assertEqual(metrics['strict_protocol_valid_rate'], .25)
        self.assertEqual(metrics['markdown_recovered'], 2)
        self.assertEqual(failures, [{'id': '3', 'error': 'missing_prediction'}])

    def test_fences_both_tasks_and_strict_mode(self):
        for task in ('classification', 'detection'):
            sample = self.sample(task)
            for tag, newline in [('json', '\n'), ('', '\n'), ('JSON', '\r\n')]:
                with self.subTest(task=task, tag=tag):
                    text = ' \n```' + tag + newline + sample['target'] + newline + '```\n '
                    result = assess(sample, {'text': text})
                    self.assertTrue(result['protocol_valid'])
                    self.assertFalse(result['strict_protocol_valid'])
                    self.assertFalse(assess(sample, {'text': text}, allow_markdown=False)['protocol_valid'])
                    self.assertIsNone(result['error'])
                    if task == 'classification':
                        self.assertEqual(parse_prediction(text, task, sample['classes']), result['truth'])
                    else:
                        self.assertEqual(match_counts(result['truth'], result['answer']), (1, 0, 0))

    def test_bad_outputs_not_repaired(self):
        cases = ['```json\n{"label":"Level2"}',
                 'Answer: {"label":"Level2"}',
                 '```json\n{"label":"Level2"}\n```\nextra',
                 '```json\n{"label":"Level2"}\n```\n```json\n{}\n```',
                 '```python\n{"label":"Level2"}\n```',
                 '{"label":"Level2","label":"Level1"}',
                 '{"label":NaN}', '{"label":Infinity}',
                 '{"label":"unknown"}', '{"label":"level2"}',
                 '{"label":"Level2","confidence":0.9}',
                 '[{"label":"Level2"}]', '{"label":true}']
        for text in cases:
            with self.subTest(text=text):
                result = assess(self.sample(), {'text': text})
                self.assertFalse(result['protocol_valid'])
                self.assertIsNone(result['answer'])
                self.assertTrue(result['error'])
                with self.assertRaises((ValueError, TypeError)):
                    parse_prediction(text, 'classification', ['Level1', 'Level2'])

    def test_detection_constraints_unchanged(self):
        empty = assess(self.sample('detection'), {'text': '```json\n[]```\n'})
        self.assertTrue(empty['protocol_valid'])
        self.assertEqual(empty['answer'], [])
        for box in [[10, 20, 10, 30], [-1, 0, 20, 30], [0, 0, 1001, 20], [0., 0, 20, 30], [False, 0, 20, 30]]:
            text = '```json\n' + json.dumps([{'label': 'car', 'bbox_2d': box}]) + '\n```'
            self.assertFalse(assess(self.sample('detection'), {'text': text})['protocol_valid'])
            with self.assertRaises(ValueError):
                parse_prediction(text, 'detection', ['car'], width=100, height=100)

    def test_detection_parser_pixel_conversion(self):
        sample = self.sample('detection')
        self.assertEqual(parse_prediction(sample['target'], 'detection', ['car'], 1000, 1000),
                         json.loads(sample['target']))

    def test_audit_rejects_generation_failure_and_incomplete_fence(self):
        sample = self.sample('detection')
        for pred in (None, {'text': sample['target'], 'error': 'thinking_not_closed'},
                     {'text': None}, {'text': '```json\n' + sample['target']}):
            with self.subTest(pred=pred):
                answer, status, error, _ = recover(pred, sample)
                self.assertIsNone(answer)
                self.assertEqual(status, 'invalid')
                self.assertTrue(error)

    def test_audit_alias_is_diagnostic_only(self):
        sample = self.sample('detection')
        text = '```json\n' + sample['target'].replace('bbox_2d', 'bbox__2d') + '\n```'
        self.assertFalse(assess(sample, {'text': text})['protocol_valid'])
        answer, status, error, _ = recover({'text': text}, sample)
        self.assertEqual(answer, json.loads(sample['target']))
        self.assertEqual(status, 'markdown_fence+bbox__2d_alias')
        self.assertIsNone(error)

    def test_generation_failure_not_rescued(self):
        r = assess(self.sample(), {'text': '{"label":"Level2"}', 'error': 'thinking_not_closed'})
        self.assertFalse(r['protocol_valid'])
        self.assertTrue(r['generation_error'])


if __name__ == '__main__':
    unittest.main()

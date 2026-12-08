import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from prepare_awq_calibration import prepare_mixed


class MixedCalibrationTest(unittest.TestCase):
    def test_reproducible_mixed_calibration_excludes_cross_version_test_images(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data3, data4 = root / 'data3', root / 'data4'

            def create(dataset, task, split, rows):
                task_root = dataset / task
                records = []
                for filename, content in rows.items():
                    relative = f'images/{split}/source/{filename}.jpg'
                    path = task_root / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(content.encode())
                    records.append({'image': relative, 'conversations': [
                        {'from': 'human', 'value': '<image> Prompt'}, {'from': 'gpt', 'value': 'Answer'}]})
                (task_root / f'{split}_qwen_categories.jsonl').write_text(
                    ''.join(json.dumps(row) + '\n' for row in records))

            for dataset in (data3, data4):
                create(dataset, 'classification', 'train', {'cls_a': 'cls_a', 'cls_b': 'cls_b'})
                create(dataset, 'classification', 'test', {'cls_test': 'cls_test'})
            create(data3, 'detection', 'train', {'shared': 'shared', 'relative-leak': 'reencoded',
                                                  'content-leak': 'test-content'})
            create(data3, 'detection', 'test', {'data3_test': 'data3_test'})
            create(data4, 'detection', 'train', {'shared': 'shared', 'added': 'added'})
            create(data4, 'detection', 'test', {'relative-leak': 'test-content'})

            with patch.dict('prepare_awq_calibration.MIXED_QUOTAS',
                            {'data3_detection': 1, 'new_data4_detection': 1, 'shared_classification': 2}):
                for output in (root / 'first', root / 'second'):
                    prepare_mixed(data3, data4, output)
            self.assertEqual((root / 'first/manifest.json').read_bytes(), (root / 'second/manifest.json').read_bytes())
            manifest = json.loads((root / 'first/manifest.json').read_text())
            self.assertEqual(manifest['tasks'], {'detection': 2, 'classification': 2})
            self.assertEqual([Path(image['source_image']).stem for image in manifest['images'][::2]],
                             ['shared', 'added'])
            for image in manifest['images']:
                self.assertTrue((root / 'first' / image['task'] / image['image']).is_file())


if __name__ == '__main__':
    unittest.main()

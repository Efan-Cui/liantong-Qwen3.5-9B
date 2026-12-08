"""Export existing Qwen JSONL to MS-SWIFT messages/images without changing annotations."""
import argparse
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_selection import record_source
from evaluation_data import PROJECT, read_jsonl, file_hash


def source_path(root, task, split, variant, data_root=None):
    suffix = '_categories' if variant == 'categories' else ''
    return (Path(data_root) if data_root is not None else Path(root)/'data')/task/f'{split}_qwen{suffix}.jsonl'


def export_path(root, task, split, variant):
    return Path(root).resolve()/'outputs/swift_data'/variant/f'{split}_{task}.jsonl'


def convert_record(row, task_root):
    conversations = row['conversations']
    if ([turn['from'] for turn in conversations] != ['human', 'gpt']
            or conversations[0]['value'].count('<image>') != 1):
        raise ValueError('Expected a single-image user/assistant record')
    image = (Path(task_root)/row['image'].replace('\\', '/')).resolve()
    image.relative_to(Path(task_root).resolve())
    if not image.is_file():
        raise FileNotFoundError(image)
    answer = json.loads(conversations[1]['value'])
    classification = Path(task_root).name == 'classification'
    objects = [answer] if classification else answer
    if not isinstance(objects, list):
        raise ValueError('Detection targets must be arrays')
    for obj in objects:
        fields = {'label'} if classification else {'label', 'bbox_2d'}
        if not isinstance(obj, dict) or set(obj) != fields or not isinstance(obj['label'], str):
            raise ValueError('Invalid target fields or label')
        if not classification:
            box = obj['bbox_2d']
            if (not isinstance(box, list) or len(box) != 4
                    or any(type(v) is not int or not 0 <= v <= 1000 for v in box)
                    or box[0] >= box[2] or box[1] >= box[3]):
                raise ValueError('Invalid normalized integer xyxy target')
    return {'messages': [{'role': 'user', 'content': conversations[0]['value']},
                         {'role': 'assistant', 'content': conversations[1]['value']}],
            'images': [str(image)]}


def export(root, variant='categories', splits=('train',), tasks=('detection', 'classification'), sources=None, destination=None, data_root=None):
    root = Path(root).resolve()
    data_root = (Path(data_root) if data_root is not None else root/'data').resolve()
    report = {'project_root': str(root), 'variant': variant, 'files': {}}
    for task in tasks:
        for split in splits:
            source = source_path(root, task, split, variant, data_root)
            target = (Path(destination)/f'{split}_{task}.jsonl') if destination else export_path(root, task, split, variant)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix('.jsonl.tmp')
            count = 0
            with temporary.open('w', encoding='utf-8', newline='\n') as stream:
                for row in read_jsonl(source):
                    if sources and record_source(row) not in sources[task]:
                        continue
                    stream.write(json.dumps(convert_record(row, data_root/task), ensure_ascii=False)+'\n')
                    count += 1
            if not count:
                temporary.unlink()
                raise ValueError(f'No selected training samples for {task}')
            temporary.replace(target)
            report['files'][f'{task}/{split}'] = {'rows': count, 'source_sha256': file_hash(source),
                                                 'export_sha256': file_hash(target), 'path': str(target)}
            print(f'Exported {task}/{split}: {count} selected samples -> {target}', flush=True)
    report_path = (Path(destination) if destination else root/'outputs/swift_data'/variant)/'export_report.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=PROJECT)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--prompt-version', choices=('categories', 'fixed'), default='categories')
    args = parser.parse_args()
    print(json.dumps(export(args.project_root, args.prompt_version, data_root=args.data_root), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

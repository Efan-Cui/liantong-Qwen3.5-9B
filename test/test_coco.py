"""Standalone Qwen3.5 COCO bbox inference (images only). No project imports.

Use --execute to run; otherwise only list/select images. See COMMANDS_COCO.md.
COCO format: https://cocodataset.org/#format-results
"""
import argparse
from collections import Counter
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import zipfile

from PIL import Image


# Official COCO category IDs have gaps; never enumerate labels as 0..79 or 1..80.
CATEGORIES = {
    1: 'person', 2: 'bicycle', 3: 'car', 4: 'motorcycle', 5: 'airplane', 6: 'bus',
    7: 'train', 8: 'truck', 9: 'boat', 10: 'traffic light', 11: 'fire hydrant',
    13: 'stop sign', 14: 'parking meter', 15: 'bench', 16: 'bird', 17: 'cat',
    18: 'dog', 19: 'horse', 20: 'sheep', 21: 'cow', 22: 'elephant', 23: 'bear',
    24: 'zebra', 25: 'giraffe', 27: 'backpack', 28: 'umbrella', 31: 'handbag',
    32: 'tie', 33: 'suitcase', 34: 'frisbee', 35: 'skis', 36: 'snowboard',
    37: 'sports ball', 38: 'kite', 39: 'baseball bat', 40: 'baseball glove',
    41: 'skateboard', 42: 'surfboard', 43: 'tennis racket', 44: 'bottle',
    46: 'wine glass', 47: 'cup', 48: 'fork', 49: 'knife', 50: 'spoon', 51: 'bowl',
    52: 'banana', 53: 'apple', 54: 'sandwich', 55: 'orange', 56: 'broccoli',
    57: 'carrot', 58: 'hot dog', 59: 'pizza', 60: 'donut', 61: 'cake', 62: 'chair',
    63: 'couch', 64: 'potted plant', 65: 'bed', 67: 'dining table', 70: 'toilet',
    72: 'tv', 73: 'laptop', 74: 'mouse', 75: 'remote', 76: 'keyboard',
    77: 'cell phone', 78: 'microwave', 79: 'oven', 80: 'toaster', 81: 'sink',
    82: 'refrigerator', 84: 'book', 85: 'clock', 86: 'vase', 87: 'scissors',
    88: 'teddy bear', 89: 'hair drier', 90: 'toothbrush',
}
LABEL_IDS = {v: k for k, v in CATEGORIES.items()}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+'\n', encoding='utf-8')
    temporary.replace(path)


def prompt(score_mode):
    text = ('Detect all objects belonging to the following categories:\n'
            + json.dumps(list(LABEL_IDS)) + '.\n\n'
            'Return the detection results as a JSON array. Each object must contain '
            '"bbox_2d": [x1, y1, x2, y2] and "label": category. '
            'Bounding boxes must use integer coordinates normalized to [0, 1000], '
            'in [x_min, y_min, x_max, y_max] order. Use only the listed category names. '
            'Return [] if no listed objects are present. Return JSON only.')
    if score_mode == 'model':
        text += ' Each object must also contain "score", a numeric confidence between 0 and 1.'
    return text


def select_images(args):
    root = args.images_dir.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if args.split == 'test-dev2017' and args.image_info is None:
        raise ValueError('test-dev2017 requires --image-info image_info_test-dev2017.json to select official IDs')
    if args.image_info:
        # Read only image metadata, never target annotations.
        info = json.loads(args.image_info.read_text(encoding='utf-8'))
        entries = [(im['id'], root/im['file_name']) for im in info['images']]
    else:
        entries = []
        for path in sorted(root.rglob('*')):
            if path.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                continue
            if not path.stem.isdecimal():
                raise ValueError(f'Cannot infer official image_id from {path.name}; supply --image-info')
            entries.append((int(path.stem), path))
    seen, selected = set(), []
    for image_id, path in sorted(entries, key=lambda x: x[0]):
        if type(image_id) is not int or image_id < 0 or image_id in seen:
            raise ValueError(f'Invalid/duplicate image_id: {image_id}')
        seen.add(image_id)
        path = path.resolve()
        path.relative_to(root)
        if not path.is_file():
            raise FileNotFoundError(path)
        selected.append({'image_id': image_id, 'path': str(path), 'bytes': path.stat().st_size})
    if args.limit:
        selected = selected[:args.limit]
    if not selected:
        raise ValueError('No images selected')
    return selected


def parse_answer(text, width, height, args, image_id):
    fence = re.fullmatch(r'```(?:json)?[ \t]*\r?\n([\s\S]*?)\s*```', text.strip(), re.I)
    def reject_constant(value):
        raise ValueError(f'Invalid JSON constant: {value}')
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate key: {key}')
            result[key] = value
        return result
    answer = json.loads(fence.group(1) if fence else text, parse_constant=reject_constant,
                        object_pairs_hook=unique_keys)
    if not isinstance(answer, list):
        raise ValueError('Expected JSON array')
    detections = []
    fields = {'label', 'bbox_2d'} | ({'score'} if args.score_mode == 'model' else set())
    for obj in answer:
        if (not isinstance(obj, dict) or set(obj) != fields or not isinstance(obj['label'], str)
                or obj['label'] not in LABEL_IDS):
            raise ValueError('Invalid fields or non-COCO label')
        box = obj['bbox_2d']
        if (not isinstance(box, list) or len(box) != 4
                or any(type(v) is not int or not 0 <= v <= 1000 for v in box)
                or box[0] >= box[2] or box[1] >= box[3]):
            raise ValueError('Invalid normalized integer xyxy box')
        score = obj['score'] if args.score_mode == 'model' else args.constant_score
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Invalid confidence score')
        x1, y1, x2, y2 = box
        detections.append({'image_id': image_id, 'category_id': LABEL_IDS[obj['label']],
                           'bbox': [x1*width/1000, y1*height/1000, (x2-x1)*width/1000, (y2-y1)*height/1000],
                           'score': float(score)})
    # Stable ordering for tied scores; no invented confidence or silent bbox repairs.
    return sorted(detections, key=lambda d: -d['score'])[:args.max_dets]


def generate(model, processor, batch, args, device):
    messages, dimensions = [], []
    for sample in batch:
        with Image.open(sample['path']) as im:
            dimensions.append(im.size)
        messages.append([{'role': 'user', 'content': [
            {'type': 'image', 'image': sample['path']}, {'type': 'text', 'text': prompt(args.score_mode)}]}])
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
        processor_kwargs={'padding': True}, return_dict=True, return_tensors='pt',
        enable_thinking=args.enable_thinking).to(device)
    stop = model.generation_config.eos_token_id
    stop = set(stop if isinstance(stop, (list, tuple)) else [stop])
    stop.add(processor.tokenizer.eos_token_id)
    stop.discard(None)
    if not stop:
        raise ValueError('Missing EOS token')
    generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
        num_beams=1, use_cache=True, synced_gpus=False, eos_token_id=sorted(stop),
        pad_token_id=processor.tokenizer.pad_token_id, return_dict_in_generate=False)
    tokens = generated[:, inputs.input_ids.shape[1]:].tolist()
    rows = []
    for sample, ids, (width, height) in zip(batch, tokens, dimensions):
        end = next((i for i, value in enumerate(ids) if value in stop), None)
        ids = ids if end is None else ids[:end+1]
        raw = processor.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        content = processor.decode(ids[:-1] if end is not None else ids,
                                   skip_special_tokens=False, clean_up_tokenization_spaces=False).strip()
        thinking, error = '', None
        if '</think>' in content:
            thinking, content = content.split('</think>', 1)
            thinking = thinking.removeprefix('<think>').strip()
        elif args.enable_thinking or '<think>' in content:
            thinking, content, error = content, '', 'thinking_not_closed'
        truncated = end is None and len(ids) >= args.max_new_tokens
        if truncated:
            error = error or 'generation_truncated'
        detections = []
        if error is None:
            try:
                detections = parse_answer(content.strip(), width, height, args, sample['image_id'])
            except (ValueError, TypeError, KeyError) as exc:
                error = str(exc)
        rows.append({'image_id': sample['image_id'], 'file_name': Path(sample['path']).name,
                     'width': width, 'height': height, 'text': content.strip(), 'raw_output': raw,
                     'thinking': thinking, 'error': error, 'truncated': truncated,
                     'output_tokens': len(ids), 'detections': detections})
    return rows


def read_shard(path, expected):
    rows = {}
    if not path.exists():
        return rows
    with path.open(encoding='utf-8') as f:
        for line in f:
            if not line.endswith('\n'):
                raise ValueError(f'Incomplete last line: {path}; repair before resuming')
            row = json.loads(line)
            ident = row['image_id']
            if ident not in expected or ident in rows:
                raise ValueError(f'Unexpected/duplicate image ID in {path}: {ident}')
            rows[ident] = row
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--adapter', type=Path, help='Exact LoRA checkpoint/final adapter directory')
    mode.add_argument('--base-only', action='store_true')
    p.add_argument('--images-dir', type=Path, required=True)
    p.add_argument('--image-info', type=Path, help='Official image_info_*.json or instances_*.json; only images field is read')
    p.add_argument('--split', choices=('test2017', 'test-dev2017', 'val2017'), default='test2017')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--merge-lora', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--enable-thinking', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--max-new-tokens', type=int)
    p.add_argument('--min-pixels', type=int, default=16384)
    p.add_argument('--max-pixels', type=int, default=458752)
    p.add_argument('--attention', choices=('sdpa', 'flash_attention_2', 'eager'), default='sdpa')
    p.add_argument('--score-mode', choices=('constant', 'model'), default='constant')
    p.add_argument('--constant-score', type=float, default=1.0)
    p.add_argument('--max-dets', type=int, default=100)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    if args.max_new_tokens is None:
        args.max_new_tokens = 8192 if args.enable_thinking else 4096
    if (args.batch_size <= 0 or args.max_new_tokens <= 0 or args.max_dets <= 0 or args.limit < 0
            or not 0 <= args.constant_score <= 1 or args.min_pixels <= 0
            or args.max_pixels < args.min_pixels or args.min_pixels % 1024 or args.max_pixels % 1024):
        p.error('Invalid batch size, length, count, score or pixel bounds')
    if args.merge_lora and not args.adapter:
        p.error('--merge-lora requires --adapter')
    samples = select_images(args)
    rank, world = int(os.getenv('RANK', '0')), int(os.getenv('WORLD_SIZE', '1'))
    local_rank = int(os.getenv('LOCAL_RANK', '0'))
    output = args.output_dir.resolve()
    if rank == 0:
        print(f'{len(samples)} images; {world} GPU process(es); batch={args.batch_size}; score={args.score_mode}', flush=True)
    if not args.execute:
        print('PREVIEW ONLY: no model loaded, no predictions written. Add --execute.')
        return
    import torch
    import torch.distributed as dist
    from transformers import AutoProcessor, AutoConfig, Qwen3_5ForConditionalGeneration
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    torch.cuda.set_device(local_rank)
    if world > 1:
        dist.init_process_group('gloo', timeout=timedelta(hours=24))
    device = f'cuda:{local_rank}'
    options = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()
               if k not in ('execute', 'resume')}
    hashes = {'script': digest(__file__)}
    if args.image_info:
        hashes['image_info'] = digest(args.image_info)
    if args.adapter:
        files = [args.adapter/'adapter_config.json', *sorted(args.adapter.glob('adapter_model*.safetensors')),
                 *sorted(args.adapter.glob('adapter_model*.bin'))]
        if len(files) < 2:
            raise ValueError('Adapter directory must contain adapter_config.json and adapter weights')
        hashes['adapter'] = {f.name: digest(f) for f in files}
    for name in ('config.json', 'generation_config.json', 'tokenizer_config.json'):
        f = Path(args.model)/name
        if f.is_file():
            hashes[name] = digest(f)
    from importlib.metadata import version
    metadata = {'options': options, 'world_size': world, 'hashes': hashes,
                'packages': {name: version(name) for name in ('torch', 'transformers', 'peft', 'Pillow')},
                'images_sha256': hashlib.sha256(json.dumps(samples, sort_keys=True).encode()).hexdigest(),
                'image_count': len(samples), 'prompt': prompt(args.score_mode)}
    if args.resume:
        if json.loads((output/'run.json').read_text()) != metadata:
            raise ValueError('Resume requires identical code, image manifest, model references and inference settings')
    elif rank == 0:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError('Choose an empty --output-dir or use --resume for the same run')
        output.mkdir(parents=True, exist_ok=True)
        write_json(output/'run.json', metadata)
    if rank == 0:
        (output/'shards').mkdir(exist_ok=True)
    if world > 1:
        dist.barrier()
    assigned = samples[rank::world]
    expected = {s['image_id'] for s in assigned}
    shard = output/'shards'/f'predictions.rank{rank}.jsonl'
    done = read_shard(shard, expected)
    pending = [s for s in assigned if s['image_id'] not in done]
    if pending:
        config = AutoConfig.from_pretrained(args.model)
        if config.model_type != 'qwen3_5' or not hasattr(config, 'vision_config'):
            raise ValueError('Expected dense multimodal Qwen3.5 base model')
        model = Qwen3_5ForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16,
                    attn_implementation=args.attention, device_map={'': device})
        if args.adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(args.adapter.resolve()), is_trainable=False)
            if args.merge_lora:
                model = model.merge_and_unload(safe_merge=True)
        model.eval()
        processor = AutoProcessor.from_pretrained(args.model)
        processor.tokenizer.padding_side = 'left'
        if processor.tokenizer.pad_token_id is None:
            if processor.tokenizer.eos_token_id is None:
                raise ValueError('Tokenizer lacks both PAD and EOS')
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
        for key, value in [('min_pixels', args.min_pixels), ('max_pixels', args.max_pixels)]:
            if hasattr(processor.image_processor, key):
                setattr(processor.image_processor, key, value)
        processor.image_processor.size['shortest_edge'] = args.min_pixels
        processor.image_processor.size['longest_edge'] = args.max_pixels
        started, count = time.perf_counter(), 0
        with shard.open('a', encoding='utf-8') as stream, torch.inference_mode():
            for start in range(0, len(pending), args.batch_size):
                rows = generate(model, processor, pending[start:start+args.batch_size], args, device)
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
                stream.flush()
                count += len(rows)
                print(f'[rank {rank}] {len(done)+count}/{len(assigned)}; '
                      f'{count/(time.perf_counter()-started):.3f} images/s', flush=True)
    else:
        shard.touch(exist_ok=True)
    if set(read_shard(shard, expected)) != expected:
        raise ValueError('Incomplete shard')
    if world > 1:
        dist.barrier()
    if rank == 0:
        all_rows = {}
        for worker in range(world):
            ids = {s['image_id'] for s in samples[worker::world]}
            rows = read_shard(output/'shards'/f'predictions.rank{worker}.jsonl', ids)
            if set(rows) != ids:
                raise ValueError(f'Incomplete rank {worker}')
            all_rows.update(rows)
        result, invalid = [], []
        for sample in samples:
            row = all_rows[sample['image_id']]
            if row['error']:
                invalid.append({'image_id': row['image_id'], 'error': row['error']})
            result.extend(row['detections'])
        # Incomplete pilot runs deliberately do not get submission-style filenames.
        name = f'detections_{args.split}_qwen35_results' if not args.limit else 'detections_preview'
        write_json(output/(name+'.json'), result)
        with zipfile.ZipFile(output/(name+'.zip'), 'w', zipfile.ZIP_DEFLATED) as archive:
            archive.write(output/(name+'.json'), arcname=name+'.json')
        write_json(output/'invalid_predictions.json', invalid)
        write_json(output/'summary.json', {
            'images': len(samples), 'detections': len(result), 'invalid_images': len(invalid),
            'errors': dict(Counter(r['error'] for r in invalid)),
            'empty_valid_images': sum(not r['error'] and not r['detections'] for r in all_rows.values()),
            'truncated_images': sum(r['truncated'] for r in all_rows.values()),
            'score_mode': args.score_mode, 'constant_score': args.constant_score,
            'max_dets_per_image': args.max_dets, 'limited_run': bool(args.limit),
            'split_membership_from_official_manifest': args.image_info is not None,
            'notes': ['No local AP: ground truth is not used.',
                      'Invalid/truncated answers contribute no detections, but remain in the image audit.',
                      'Constant scores are not calibrated confidence; ties affect AP.',
                      'Model-generated scores, when enabled, are also not calibrated.',
                      'JSON format does not establish official split completeness or submission acceptance.']})
        print('COCO results:', output/(name+'.json'), flush=True)
        print(f'Invalid images: {len(invalid)}/{len(samples)}; inspect summary.json before submitting.', flush=True)
    if world > 1:
        dist.barrier()


if __name__ == '__main__':
    try:
        main()
    finally:
        import sys
        if 'torch.distributed' in sys.modules:
            import torch.distributed as dist
            if dist.is_initialized():
                dist.destroy_process_group()

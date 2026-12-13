"""Protocol-only postprocessing; does not load a model or require GPU packages."""
import json
import math
import re


def strip_json_fence(text):
    """Unwrap one complete JSON/unlabelled code block; do not extract prose."""
    text = text.strip()
    fence = re.fullmatch(r'```(?:json)?[ \t]*\r?\n([\s\S]*?)\s*```', text, re.IGNORECASE)
    return fence.group(1).strip() if fence else text


def strict_json(text):
    def no_constant(value):
        raise ValueError(f'Non-JSON number: {value}')

    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate JSON key: {key}')
            result[key] = value
        return result

    return json.loads(text, parse_constant=no_constant, object_pairs_hook=unique_keys)


def validate_answer(answer, sample):
    """One shared schema for metrics, parsing and diagnostic recovery."""
    def label_ok(obj, fields):
        return (isinstance(obj, dict) and set(obj) == fields
                and isinstance(obj['label'], str) and obj['label'] in sample['classes'])

    if sample['task'] == 'classification':
        if not label_ok(answer, {'label'}):
            raise ValueError('Expected one valid classification label')
    elif sample['task'] == 'detection':
        if not isinstance(answer, list):
            raise ValueError('Expected a detection array')
        for obj in answer:
            if not label_ok(obj, {'label', 'bbox_2d'}):
                raise ValueError('Invalid detection label or fields')
            box = obj['bbox_2d']
            if (not isinstance(box, list) or len(box) != 4
                    or any(type(v) is not int or not 0 <= v <= 1000 for v in box)
                    or box[2] <= box[0] or box[3] <= box[1]):
                raise ValueError('Expected nondegenerate integer box in [0, 1000]')
    else:
        raise ValueError(f'Unsupported task: {sample["task"]}')
    return answer


def qwen_bbox_to_pixel(bbox, image_width, image_height):
    if (any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
            for v in (image_width, image_height)) or len(bbox) != 4):
        raise ValueError('Invalid image dimensions or bbox length')
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in bbox):
        raise ValueError('Coordinates must be finite numbers')
    if any(not 0 <= v <= 1000 for v in bbox):
        raise ValueError('Coordinates must be in [0, 1000]')
    coords = bbox
    if coords[2] <= coords[0] or coords[3] <= coords[1]:
        raise ValueError('Degenerate box')
    result = [round(v/1000*size) for v, size in zip(coords, [image_width, image_height]*2)]
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ValueError('Degenerate pixel box')
    return result


def parse_prediction(text, task, classes, width=None, height=None):
    answer = validate_answer(strict_json(strip_json_fence(text)), {'task': task, 'classes': classes})
    if task == 'classification':
        return answer
    result = []
    for obj in answer:
        box = obj['bbox_2d']
        pixels = qwen_bbox_to_pixel(box, width, height)
        result.append({'label': obj['label'], 'bbox_2d': pixels})
    return result

# Shared inference protocol utilities.

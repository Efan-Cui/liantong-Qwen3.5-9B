"""Accuracy for numeric, choice and exact-answer visual questions."""
from decimal import Decimal, InvalidOperation
import re
import unicodedata

from inference_protocol import strip_json_fence


def normalized(value):
    return ' '.join(unicodedata.normalize('NFKC', str(value)).casefold().split()).strip()


def number(value):
    text = normalized(value).removesuffix('。')
    words = ('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty').split()
    if text.removesuffix('.') in words:
        return Decimal(words.index(text.removesuffix('.')))
    # Accept a complete numeric answer, not the first number buried in reasoning.
    if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)', text):
        return None
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def choices(value):
    text = unicodedata.normalize('NFKC', str(value)).strip().upper()
    text = re.sub(r'^(?:ANSWER\s*[:：]?|答案\s*[:：]?|选项\s*[:：]?)\s*', '', text)
    if not re.fullmatch(r'[A-H\s,，、;；.。()]+', text):
        return None
    letters = re.findall('[A-H]', text)
    return ''.join(sorted(set(letters))) if letters else None


def assess_understanding(sample, prediction):
    missing = prediction is None
    error = 'missing_prediction' if missing else prediction.get('error')
    text = '' if missing else prediction.get('text', '')
    if not isinstance(text, str):
        error, text = 'non_text_prediction', ''
    if not text.strip() and not error:
        error = 'empty_answer'
    kind = sample['task_type']; refs = sample['references']
    if kind not in ('number', 'mcq', 'exact'):
        raise ValueError(f'Unsupported QA type: {kind}')
    score = 0.0; exact = 0.0
    if not error:
        text = strip_json_fence(text)
        exact = float(any(normalized(text) == normalized(ref) for ref in refs))
        if kind == 'number':
            n = number(text)
            score = float(n is not None and any(n == number(ref) for ref in refs))
        elif kind == 'mcq':
            answer = choices(text)
            score = float(answer is not None and any(answer == choices(ref) for ref in refs))
        elif kind == 'exact':
            score = exact
    return {'sample': sample, 'missing': missing, 'generation_error': bool(prediction and prediction.get('error')),
            'truncated': bool(prediction and prediction.get('truncated')), 'error': error,
            'score': score}


def understanding_metrics(records):
    correct = sum(r['score'] for r in records)
    accuracy = correct/len(records) if records else None
    return {'samples': len(records),
            **{key: sum(bool(r[key]) for r in records) for key in ('missing', 'generation_error', 'truncated')},
            'empty_or_error': sum(bool(r['error']) for r in records),
            'correct': int(correct), 'accuracy': accuracy,
            'qa_scored_samples': len(records), 'qa_correct': int(correct),
            'qa_accuracy': accuracy}

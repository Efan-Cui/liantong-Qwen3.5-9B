"""Build traceable crops from existing predictions, without model inference."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sys

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT/'evaluation'))
from evaluate_predictions import assess, iou
from evaluation_data import load_samples, fingerprint

SOURCES = {'SHWD', 'ACDC', 'DAWN', 'chef1', 'ODinW-13/PascalVOC'}
SEED = 20261026


def read_jsonl(path):
    with path.open(encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def source(row):
    return '/'.join(Path(row['image']).parts[2:-1])


def area(box):
    return (box[2]-box[0])*(box[3]-box[1])/1e6


def unmatched(truth, prediction):
    # Same ordering and augmenting-path algorithm as evaluate_predictions.match_counts.
    edges = [[j for j, gt in enumerate(truth)
              if pred['label'] == gt['label'] and iou(pred['bbox_2d'], gt['bbox_2d']) >= .5]
             for pred in prediction]
    matched = {}

    def augment(i, visited):
        for j in edges[i]:
            if j not in visited:
                visited.add(j)
                if j not in matched or augment(matched[j], visited):
                    matched[j] = i
                    return True
        return False

    for i in range(len(prediction)):
        augment(i, set())
    return set(range(len(truth))) - set(matched)


def feature(values):
    median = float(np.median([v[0] for v in values]))
    small = [v for v in values if v[0] <= median]
    missed = [v[0] for v in small if v[1]]
    return {'objects': len(values), 'median_area': median, 'small_objects': len(small),
            'small_unmatched': len(missed),
            'threshold': float(np.quantile(missed, .9)) if len(small) >= 5 and missed else None}


def features(run, original):
    samples = load_samples(PROJECT, tasks=['detection'], data_root=original)
    metadata = json.loads((run/'run.json').read_text(encoding='utf-8'))
    assert fingerprint(samples) == metadata['selected_data_sha256'], 'Prediction / ground truth fingerprint mismatch'
    records = read_jsonl(run/'predictions.jsonl')
    indexed = {r['id']: r for r in records}
    assert len(indexed) == len(records) and set(indexed) == {s['id'] for s in samples}
    groups, pooled, missed_by_image = defaultdict(list), defaultdict(list), {}
    excluded = Counter()
    for sample in samples:
        src = sample['source']
        if src not in SOURCES:
            continue
        record = assess(sample, indexed[sample['id']])
        if not record['protocol_valid']:
            excluded[src] += 1
            continue
        missed = unmatched(record['truth'], record['answer'])
        missed_by_image[sample['image']] = missed
        for j, obj in enumerate(record['truth']):
            value = (area(obj['bbox_2d']), j in missed)
            groups[(src, obj['label'])].append(value)
            pooled[src].append(value)
    pooled_stats = {s: feature(v) for s, v in pooled.items()}
    stats = {}
    for (src, label), values in groups.items():
        f = feature(values)
        f['fallback_to_source'] = f['small_objects'] < 5
        if f['fallback_to_source']:
            f['threshold'] = pooled_stats[src]['threshold']
            f['effective_small_median'] = pooled_stats[src]['median_area']
        else:
            f['effective_small_median'] = f['median_area']
        stats[src+'|'+label] = f
    return stats, missed_by_image, {'by_source_class': stats, 'by_source': pooled_stats,
                                   'invalid_images_excluded': dict(excluded),
                                   'prediction_sha256': digest(run/'predictions.jsonl'),
                                   'ground_truth_fingerprint': fingerprint(samples)}


def yolo_boxes(task, row, classes, w, h):
    path = task/Path(row['image'].replace('images/', 'labels/', 1)).with_suffix('.txt')
    boxes, ids = [], []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        parts = line.split()
        assert len(parts) == 5, path
        idx = int(parts[0]); x, y, bw, bh = map(float, parts[1:])
        box = np.array([(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h])
        assert np.isfinite(box).all() and 0 <= idx < len(classes), path
        assert box[2] > box[0] and box[3] > box[1], path
        assert min(box) >= -1e-6 and box[2] <= w+1e-6 and box[3] <= h+1e-6, path
        # Only snap floating-point round-off at exact pixel edges.
        box = np.where(abs(box-np.rint(box)) < 1e-7, np.rint(box), box)
        boxes.append(box); ids.append(idx)
    truth = json.loads(row['conversations'][1]['value'])
    assert len(truth) == len(boxes), path
    for gt, idx, b in zip(truth, ids, boxes):
        assert gt['label'] == classes[idx], path
        assert max(abs(np.array(gt['bbox_2d'])-b/np.array([w,h,w,h])*1000)) <= 1.01, path
    return np.array(boxes, dtype=float).reshape(-1,4), ids


def candidates(boxes, w, h, small):
    cw, ch = max(1, round(w*.5)), max(1, round(h*.5))
    centers = (boxes[:, :2]+boxes[:, 2:])/2
    anchors = list(centers)
    for i, center in enumerate(centers):
        nearest = [j for j in np.argsort(((centers-center)**2).sum(axis=1), kind='stable') if j != i][:3]
        group = boxes[[i]+nearest]
        anchors.append((group[:, :2].min(axis=0)+group[:, 2:].max(axis=0))/2)
    windows = set()
    for cx, cy in anchors:
        for dx in (-.1, 0, .1):
            for dy in (-.1, 0, .1):
                x = max(0, min(w-cw, round(cx-cw/2+dx*cw)))
                y = max(0, min(h-ch, round(cy-ch/2+dy*ch)))
                windows.add((x,y,x+cw,y+ch))
    valid, rejected = [], Counter()
    for window in sorted(windows):
        x,y,x2,y2 = window
        intersect = (boxes[:,0] < x2)&(boxes[:,2] > x)&(boxes[:,1] < y2)&(boxes[:,3] > y)
        inside = (boxes[:,0] >= x)&(boxes[:,2] <= x2)&(boxes[:,1] >= y)&(boxes[:,3] <= y2)
        if np.any(intersect & ~inside):
            rejected['cuts_known_object'] += 1; continue
        indices = np.flatnonzero(inside).tolist()
        if not indices:
            rejected['empty_window'] += 1; continue
        b = boxes[indices]-np.array([x,y,x,y])
        norm = np.rint(b/np.array([cw,ch,cw,ch])*1000).astype(int)
        if np.any(norm[:,2:] <= norm[:,:2]) or np.any(norm<0) or np.any(norm>1000):
            rejected['degenerate_quantization'] += 1; continue
        margin = float(np.min(np.column_stack((b[:,0]/cw,b[:,1]/ch,(cw-b[:,2])/cw,(ch-b[:,3])/ch))))
        key = (len(indices)>30, -len(set(indices)&small), -margin, window)
        valid.append((key, {'window':list(window),'indices':indices}))
    chosen, covered = [], set()
    for _, item in sorted(valid, key=lambda item:item[0]):
        if set(item['indices'])-covered:
            chosen.append(item); covered.update(item['indices'])
        if len(chosen) == 3:
            break
    return chosen, rejected


def select_quota(jobs, cap):
    by_source = defaultdict(list)
    for job in jobs:
        by_source[job['source']].append(job)
    total = len(jobs)
    if total <= cap:
        return jobs
    quotas = {s: len(v)*cap//total for s,v in by_source.items()}
    order = sorted(by_source, key=lambda s: (-(len(by_source[s])*cap % total),s))
    for s in order[:cap-sum(quotas.values())]:
        quotas[s] += 1
    selected = []
    rng = random.Random(SEED)
    for s in sorted(by_source):
        remaining = quotas[s]
        for rank in range(1,4):
            group = [j for j in by_source[s] if j['crop_number']==rank]
            rng.shuffle(group)
            selected.extend(group[:remaining]); remaining -= min(remaining,len(group))
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=PROJECT/'data_new_2')
    p.add_argument('--original-data', type=Path, default=PROJECT/'data_new')
    p.add_argument('--prediction-dir', type=Path, default=PROJECT/'outputs/eval-lora-detection-10epochs-newdata')
    args = p.parse_args()
    root = args.data_root.resolve(); task = root/'detection'; audit = root/'crop_augmentation'
    assert not audit.exists() and not (root/'crop_test').exists(), 'Existing crop output: refusing to stack augmentation'
    assert not any(task.rglob('*_aug_crop*')), 'Existing crop files'
    classes = (task/'classes.txt').read_text(encoding='utf-8-sig').splitlines()
    rows = {}; variants = {}
    for split in ('train','test'):
        rows[split] = read_jsonl(task/f'{split}_qwen_categories.jsonl')
        variants[split] = read_jsonl(task/f'{split}_qwen.jsonl')
        assert len(rows[split])==len(variants[split])
        assert len({r['image'] for r in rows[split]})==len(rows[split])
        for a,b in zip(rows[split],variants[split]):
            assert a['image']==b['image'] and a['conversations'][1]==b['conversations'][1]
    assert len(rows['train'])==28281 and len(rows['test'])==8376
    print('Deriving missed-object size features from existing predictions...', flush=True)
    stats, misses, feature_report = features(args.prediction_dir, args.original_data)
    audit.mkdir()
    write_json(audit/'size_features.json', feature_report)
    original_files = sorted(p for p in root.rglob('*') if p.is_file() and audit not in p.parents)
    print(f'Hashing {len(original_files)} original files...', flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes = dict(zip((str(p.relative_to(root)) for p in original_files), pool.map(digest, original_files)))
    write_json(audit/'original_sha256.json', hashes)
    backup = audit/'backup'; backup.mkdir()
    for name in ('train_qwen.jsonl','train_qwen_categories.jsonl'):
        shutil.copy2(task/name, backup/name)
    reports = {}; all_jobs = []
    for split in ('train','test'):
        jobs = []; counters = defaultdict(Counter); window_rejections = Counter()
        for index,row in enumerate(rows[split]):
            src = source(row)
            if src not in SOURCES:
                continue
            c = counters[src]; c['original_images'] += 1
            truth = json.loads(row['conversations'][1]['value'])
            small = set()
            for j,obj in enumerate(truth):
                f = stats.get(src+'|'+obj['label'])
                if f is None or f['threshold'] is None:
                    continue
                if split=='train' and area(obj['bbox_2d']) <= f['threshold']:
                    small.add(j)
                elif split=='test' and j in misses.get(row['image'],set()) and area(obj['bbox_2d']) <= f['effective_small_median']:
                    small.add(j)
            if not small and len(truth)<16:
                c['not_candidate'] += 1; continue
            c['candidate_images'] += 1
            with Image.open(task/row['image']) as im:
                w,h = im.size
            boxes,ids = yolo_boxes(task,row,classes,w,h)
            selected,rejections = candidates(boxes,w,h,small)
            window_rejections.update(rejections)
            if not selected:
                c['no_legal_window'] += 1
            else:
                c['images_with_legal_crops'] += 1
            for k,item in enumerate(selected,1):
                jobs.append({'split':split,'row_index':index,'source':src,'original_image':row['image'],
                             'crop_number':k, **item})
            if index%500==0:
                print(split,index,'/',len(rows[split]),'legal crops',len(jobs),flush=True)
        selected = select_quota(jobs,len(rows[split]))
        selected.sort(key=lambda j:(j['row_index'],j['crop_number']))
        for j in selected:
            counters[j['source']]['selected_crops'] += 1
        all_jobs.extend(selected)
        reports[split] = {'original_images':len(rows[split]),'cap':len(rows[split]),
                          'legal_crops_before_cap':len(jobs),'selected_crops':len(selected),
                          'by_source':{s:dict(c) for s,c in counters.items()},
                          'window_rejection_counts':dict(window_rejections)}
        print(split,reports[split],flush=True)
    write_json(audit/'selection_report.json',reports)
    stage = audit/'staging'; stage.mkdir()
    staged_task = {'train':stage/'detection','test':stage/'crop_test/detection'}
    additions = {s:{v:[] for v in ('','_categories')} for s in ('train','test')}
    manifest = []; per_class = defaultdict(Counter); destinations=set()
    for n,job in enumerate(all_jobs):
        split = job['split']; row=rows[split][job['row_index']]
        rel=Path(row['image']); target=rel.with_name(rel.stem+f'_aug_crop{job["crop_number"]}.png')
        out=staged_task[split]/target; out.parent.mkdir(parents=True,exist_ok=True)
        assert str(out) not in destinations and not out.exists(); destinations.add(str(out))
        with Image.open(task/row['image']) as im:
            w,h=im.size; boxes,ids=yolo_boxes(task,row,classes,w,h)
            crop=im.crop(tuple(job['window'])).convert('RGB')
            crop.save(out,format='PNG',compress_level=1)
        x,y,x2,y2=job['window']; cw,ch=x2-x,y2-y
        answer=[]; label_lines=[]
        for j in job['indices']:
            b=boxes[j]-np.array([x,y,x,y]); cls=classes[ids[j]]
            norm=np.rint(b/np.array([cw,ch,cw,ch])*1000).astype(int).tolist()
            answer.append({'label':cls,'bbox_2d':norm})
            yo=[(b[0]+b[2])/2/cw,(b[1]+b[3])/2/ch,(b[2]-b[0])/cw,(b[3]-b[1])/ch]
            label_lines.append(str(ids[j])+' '+' '.join(format(v,'.17g') for v in yo))
            per_class[split][cls]+=1
        lab=staged_task[split]/Path(str(target).replace('images','labels',1)).with_suffix('.txt')
        lab.parent.mkdir(parents=True,exist_ok=True);lab.write_text('\n'.join(label_lines)+'\n',encoding='utf-8')
        for suffix,original in (('_categories',row),('',variants[split][job['row_index']])):
            new=deepcopy(original);new['image']=target.as_posix()
            new['conversations'][1]['value']=json.dumps(answer,ensure_ascii=False,separators=(',',':'))
            additions[split][suffix].append(new)
        manifest.append({**job,'output_image':target.as_posix(),'output_label':lab.relative_to(staged_task[split]).as_posix(),
                         'original_size':[w,h],'crop_size':[cw,ch], 'image_sha256':digest(out),'label_sha256':digest(lab)})
        if n%200==0:print('Rendered',n,'/',len(all_jobs),flush=True)
    print('Validating every generated crop and annotation...',flush=True)
    for m,row in zip(manifest,additions['train']['_categories']+additions['test']['_categories']):
        split=m['split']; dest=staged_task[split]
        with Image.open(dest/m['output_image']) as im:
            im.load();assert list(im.size)==m['crop_size']
        b,ids=yolo_boxes(dest,row,classes,*m['crop_size'])
        original=rows[split][m['row_index']]
        ob,_=yolo_boxes(task,original,classes,*m['original_size'])
        x,y,x2,y2=m['window']
        intersect=(ob[:,0]<x2)&(ob[:,2]>x)&(ob[:,1]<y2)&(ob[:,3]>y)
        inside=(ob[:,0]>=x)&(ob[:,2]<=x2)&(ob[:,1]>=y)&(ob[:,3]<=y2)
        assert not np.any(intersect&~inside)
        assert np.flatnonzero(inside).tolist()==m['indices']
        assert np.allclose(b,ob[m['indices']]-[x,y,x,y],atol=1e-6,rtol=0)
    for split in ('train','test'):
        for suffix in ('','_categories'):
            out=staged_task[split]/f'{split}_qwen{suffix}.jsonl';out.parent.mkdir(parents=True,exist_ok=True)
            with out.open('wb') as stream:
                if split=='train':
                    content=(backup/out.name).read_bytes();stream.write(content)
                    if content and not content.endswith(b'\n'):stream.write(b'\n')
                for row in additions[split][suffix]:
                    stream.write((json.dumps(row,ensure_ascii=False)+'\n').encode())
        shutil.copy2(task/'classes.txt',staged_task[split]/'classes.txt')
        reports[split]['added_objects_by_class']=dict(per_class[split])
        reports[split]['final_records']=len(additions[split][''])+(len(rows[split]) if split=='train' else 0)
    with (audit/'manifest.jsonl').open('w',encoding='utf-8') as stream:
        for m in manifest:stream.write(json.dumps(m,ensure_ascii=False)+'\n')
    print('Checking original file hashes before commit...',flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path,current in zip(original_files,pool.map(digest,original_files)):
            assert current==hashes[str(path.relative_to(root))],f'Original changed: {path}'
    # New paths are checked in full before any installation. Originals are never moved.
    new_files=[]
    for file in stage.rglob('*'):
        if not file.is_file():continue
        relative=file.relative_to(stage)
        if relative.parts[0]=='detection' and len(relative.parts)==2:continue
        destination=root/relative
        assert not destination.exists(),destination
        new_files.append((file,destination))
    for file,destination in new_files:
        destination.parent.mkdir(parents=True,exist_ok=True);file.replace(destination)
    for suffix in ('','_categories'):
        name=f'train_qwen{suffix}.jsonl'
        (stage/'detection'/name).replace(task/name)
    counts=Counter(m['split']+'|'+m['original_image'] for m in manifest)
    assert max(counts.values(),default=0)<=3
    for m in manifest:
        base=task if m['split']=='train' else root/'crop_test/detection'
        assert digest(base/m['output_image'])==m['image_sha256']
        assert digest(base/m['output_label'])==m['label_sha256']
    changed={'detection/train_qwen.jsonl','detection/train_qwen_categories.jsonl'}
    protected=[p for p in original_files if p.relative_to(root).as_posix() not in changed]
    print('Verifying unchanged original/test/classification files after commit...',flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path,current in zip(protected,pool.map(digest,protected)):
            assert current==hashes[str(path.relative_to(root))],path
    write_json(audit/'report.json',{'status':'complete','seed':SEED,'splits':reports,
               'original_files_verified':len(protected),'original_training_records_preserved':True,
               'all_generated_crops_validated':len(manifest),
               'test_note':'Error-selected diagnostic crops; not independent blind evaluation; never mix with original test AP.'})
    print('COMPLETE',json.dumps(reports,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()

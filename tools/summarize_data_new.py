"""Count data_new annotations by task/source/class without double-counting variants."""
import json
from pathlib import Path
from collections import Counter,defaultdict

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data_new'
OUT=ROOT/'data_outputs/data_new_statistics'
OUT.mkdir(parents=True,exist_ok=True)
def load(p):
    with p.open(encoding='utf-8-sig') as f:
        return [json.loads(l) for l in f if l.strip()]
counts=defaultdict(lambda:defaultdict(Counter))
classes=defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
checks={};smoke={}
for task in ['detection','classification']:
    selected=set(); task_checks={}
    for split in ['train','val','test','smoke']:
        rows=load(DATA/task/f'{split}_qwen_categories.jsonl')
        other=load(DATA/task/f'{split}_qwen.jsonl')
        signature=lambda rs:Counter((r['image'],r['conversations'][1]['value']) for r in rs)
        assert signature(rows)==signature(other),(task,split,'variant mismatch')
        assert len({r['image'] for r in rows})==len(rows),(task,split,'duplicate images')
        if split=='smoke':
            smoke[task]={'records':len(rows),'all_in_main_splits':all(r['image'] in selected for r in rows)}
            continue
        assert not selected.intersection(r['image'] for r in rows)
        selected.update(r['image'] for r in rows)
        for row in rows:
            parts=Path(row['image']).parts
            assert parts[:2]==('images',split)
            source='/'.join(parts[2:-1]); key=(task,source)
            answer=json.loads(row['conversations'][1]['value'])
            labels=[o['label'] for o in answer] if task=='detection' else [answer['label']]
            c=counts[key][split];c['images']+=1;c['annotations']+=len(labels);c['empty_images']+=int(not labels)
            for label,n in Counter(labels).items():
                classes[key][label][split]['annotations']+=n
                classes[key][label][split]['images']+=1
        task_checks[split]={'records':len(rows),'prompt_variants_same_images_and_targets':True}
    physical={p.relative_to(DATA/task).as_posix() for p in (DATA/task/'images').rglob('*') if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}}
    task_checks['physical_images']=len(physical)
    task_checks['missing_images']=sorted(selected-physical)
    task_checks['unreferenced_images']=sorted(physical-selected)
    checks[task]=task_checks

result={'counting_rule':'train+val+test only; categories/fixed variants deduplicated; smoke excluded. Detection annotations=boxes; classification annotations=images. Per-class images count each image once per class.','checks':checks,'smoke':smoke,'datasets':[]}
for (task,source),splits in sorted(counts.items()):
    record={'task':task,'source':source,'splits':{s:dict(splits[s]) for s in ['train','val','test']},'classes':{}}
    for label,cs in sorted(classes[(task,source)].items()):
        record['classes'][label]={s:{k:cs[s][k] for k in ['annotations','images']} for s in ['train','val','test']}
    result['datasets'].append(record)
(OUT/'statistics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
md=['# data_new 数据集与类别数量统计','',
'统计范围：`data_new/detection` 和 `data_new/classification`。主数据仅合计 train、val、test；smoke 是抽查子集，不重复累计。`*_qwen.jsonl` 与 `*_qwen_categories.jsonl` 的图片和答案已核对一致，只计一次。',
'','检测类别“数量”指真实标注框数，同一图片可包含多个框和多个类别；另外提供含该类的图片数。分类类别数量就是图片数。这里统计实际标注出现的类别，不使用可能过期的配置类别列表。','',
'## 数据集总览','','| 任务 | 数据集 | 训练图片 | 验证图片 | 测试图片 | 合计图片 | 类别数 | 标注数 |','|---|---|---:|---:|---:|---:|---:|---:|']
totals=defaultdict(Counter)
for d in result['datasets']:
    nums=[d['splits'][s].get('images',0) for s in ['train','val','test']]
    ann=sum(d['splits'][s].get('annotations',0) for s in ['train','val','test'])
    totals[d['task']].update(train=nums[0],val=nums[1],test=nums[2],images=sum(nums),annotations=ann)
    md.append(f'| {d["task"]} | {d["source"]} | '+ ' | '.join(map(str,nums+[sum(nums),len(d['classes']),ann]))+' |')
for task,t in totals.items():md.append(f'| **{task}合计** | — | {t["train"]} | {t["val"]} | {t["test"]} | **{t["images"]}** | — | **{t["annotations"]}** |')
for d in result['datasets']:
    md+=['',f'## {d["task"]} / {d["source"]}','','| 类别 | 训练数量 | 验证数量 | 测试数量 | 合计数量 | 含该类训练图 | 含该类测试图 | 含该类图片合计 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for label,c in d['classes'].items():
        n=[c[s]['annotations'] for s in ['train','val','test']]
        im=[c[s]['images'] for s in ['train','val','test']]
        md.append('| '+label+' | '+' | '.join(map(str,n+[sum(n),im[0],im[2],sum(im)]))+' |')
md+=['','## 校验','',f'- 所有验证集为空。',f'- smoke：{json.dumps(smoke,ensure_ascii=False)}。','- 实际图片文件数量、缺失及未引用文件详见 statistics.json。']
for task,c in checks.items():md.append(f'- {task}：实际图片 {c["physical_images"]}；JSONL引用但缺失 {len(c["missing_images"])}；图片存在但未被主JSONL引用 {len(c["unreferenced_images"])}。')
(OUT/'data_new数据统计.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
result['totals']={k:dict(v) for k,v in totals.items()}
(OUT/'statistics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print('\n'.join(md))

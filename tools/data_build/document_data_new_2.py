"""Recount active data_new_2 annotations and produce documentation-only statistics."""
from collections import Counter, defaultdict
import hashlib
from itertools import zip_longest
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]/'data_new_2'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    result = {'date': '2026-11-04', 'basis': 'active JSONL; image/label path inventories', 'datasets': {}}
    catalog = json.loads((ROOT/'dataset_categories.json').read_text(encoding='utf-8'))
    for name in ('detection', 'classification', 'crop_test/detection'):
        task = name.split('/')[-1]
        base = ROOT/name
        classes = (base/'classes.txt').read_text(encoding='utf-8-sig').splitlines()
        images = {p.relative_to(base).as_posix() for p in (base/'images').rglob('*') if p.is_file()}
        labels = {p.relative_to(base).as_posix() for p in (base/'labels').rglob('*.txt')}
        data = {'classes': classes, 'image_files': len(images), 'label_files': len(labels), 'splits': {}}
        seen_main = set()
        for split in ('train','test','val','smoke'):
            fixed, variants = base/f'{split}_qwen.jsonl', base/f'{split}_qwen_categories.jsonl'
            if not fixed.exists():
                continue
            stats = {'records': 0, 'original': 0, 'crop': 0, 'objects': 0, 'by_source': {},
                     'by_class': Counter(), 'by_class_original': Counter(), 'by_class_crop': Counter(),
                     'prompt_differences': 0, 'sha256': {fixed.name:digest(fixed), variants.name:digest(variants)}}
            seen = set()
            with fixed.open(encoding='utf-8') as f, variants.open(encoding='utf-8') as v:
                for a,b in zip_longest(f,v):
                    assert a is not None and b is not None
                    r,q = json.loads(a),json.loads(b)
                    assert r['image']==q['image'] and r['conversations'][1]==q['conversations'][1]
                    image = r['image'].replace('\\','/')
                    assert image in images and image not in seen, image
                    label = str(Path(image.replace('images/','labels/',1)).with_suffix('.txt')).replace('\\','/')
                    assert label in labels, label
                    seen.add(image)
                    if split!='smoke':
                        assert image not in seen_main
                        seen_main.add(image)
                    source='/'.join(image.split('/')[2:-1])
                    assert source in catalog[task]
                    crop='_aug_crop' in Path(image).stem
                    answer=json.loads(r['conversations'][1]['value'])
                    names=[o['label'] for o in answer] if task=='detection' else [answer['label']]
                    assert set(names)<=set(classes) and set(names)<=set(catalog[task][source])
                    s=stats['by_source'].setdefault(source,{'records':0,'original':0,'crop':0,'objects':0,'classes':{}})
                    for category,count in Counter(names).items():
                        entry=s['classes'].setdefault(category,{'images':0,'objects':0,
                            'original_images':0,'original_objects':0,'crop_images':0,'crop_objects':0})
                        entry['images']+=1
                        entry['objects']+=count
                        entry['crop_images' if crop else 'original_images']+=1
                        entry['crop_objects' if crop else 'original_objects']+=count
                    for target in (s,stats):
                        target['records']+=1;target['crop' if crop else 'original']+=1
                        target['objects']+=len(names)
                    stats['by_class'].update(names)
                    stats['by_class_crop' if crop else 'by_class_original'].update(names)
                    stats['prompt_differences']+=r['conversations'][0]['value']!=q['conversations'][0]['value']
            for source_counts in stats['by_source'].values():
                assert sum(c['objects'] for c in source_counts['classes'].values())==source_counts['objects']
                for c in source_counts['classes'].values():
                    assert c['images']==c['original_images']+c['crop_images']
                    assert c['objects']==c['original_objects']+c['crop_objects']
                    assert c['images']<=source_counts['records'] and c['images']<=c['objects']
            data['splits'][split]=stats
        data['unreferenced_image_files']=len(images-seen_main)
        result['datasets'][name]=data
        print(name, {s:v['records'] for s,v in data['splits'].items()}, flush=True)
    result['passed']=True
    (ROOT/'dataset_statistics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 当前数据统计明细','', '核对日期：2026-11-04。统计来自活动 JSONL，不使用历史报告数量。检测计数单位为框，分类计数单位为图片。两种 JSONL 是同一批样本的提示词版本，不能相加。','']
    for name,data in result['datasets'].items():
        lines += [f'## {name}', '',f"全局 classes.txt：{len(data['classes'])} 类；磁盘图片 {data['image_files']} 个、TXT 标签 {data['label_files']} 个；未被 train/test/val 引用的图片 {data['unreferenced_image_files']} 个。",'',
                  '| 划分 | 记录数 | 整图 | 裁剪图 | 框数/分类图片数 |','|---|---:|---:|---:|---:|']
        for split,s in data['splits'].items():
            lines.append(f"| {split} | {s['records']} | {s['original']} | {s['crop']} | {s['objects']} |")
        lines += ['', ('smoke 为既有子集，不应额外计入训练/测试规模。' if 'smoke' in data['splits'] else '本目录仅提供独立检测裁剪测试，不提供训练、验证或smoke入口。'),'',
                  '| 来源 | train整图 | train裁剪 | train总计 | test图片 | test框/分类图片 |','|---|---:|---:|---:|---:|---:|']
        sources=sorted({k for s in data['splits'].values() for k in s['by_source']})
        for source in sources:
            tr=data['splits'].get('train',{}).get('by_source',{}).get(source,{})
            te=data['splits'].get('test',{}).get('by_source',{}).get(source,{})
            lines.append(f"| {source} | {tr.get('original',0)} | {tr.get('crop',0)} | {tr.get('records',0)} | {te.get('records',0)} | {te.get('objects',0)} |")
        lines += ['', '| 类别ID | 类别 | train整图框/图片 | train裁剪框 | train总计 | test |','|---:|---|---:|---:|---:|---:|---:|']
        tr=data['splits'].get('train',{});te=data['splits'].get('test',{})
        for i,c in enumerate(data['classes']):
            lines.append(f"| {i} | {c} | {tr.get('by_class_original',{}).get(c,0)} | {tr.get('by_class_crop',{}).get(c,0)} | {tr.get('by_class',{}).get(c,0)} | {te.get('by_class',{}).get(c,0)} |")
        lines += ['']
        task=name.split('/')[-1]
        lines += ['### 来源中的类别数量', '',
                  '实际类别数按该来源的真实标注统计，不按配置词表计数；合计为train/test/val类别的并集，不包含smoke重复子集。配置允许但没有实际样本的类别单独列出。', '',
                  '| 来源 | 配置允许类别数 | train实际类别数 | test实际类别数 | val实际类别数 | 实际类别并集数 |',
                  '|---|---:|---:|---:|---:|---:|']
        source_classes={}
        for source in sources:
            groups={split:data['splits'].get(split,{}).get('by_source',{}).get(source,{}).get('classes',{})
                    for split in ('train','test','val')}
            present=set().union(*(set(g) for g in groups.values()))
            source_classes[source]=(groups,present)
            lines.append(f"| {source} | {len(catalog[task][source])} | {len(groups['train'])} | {len(groups['test'])} | {len(groups['val'])} | {len(present)} |")
        lines += ['', '### 来源—类别明细', '',
                  '图片数为包含该类至少一个标注的记录数，同一图片内多个同类框只计一张。检测图可以同时包含多个类别，各类图片数不能相加当作来源总图片数。裁剪图按独立记录计数，来源于同一整图的多个裁剪不合并。', '',
                  '检测表单元格为“图片数 / 框数”；训练合计包含整图与裁剪。裁剪测试单独列出，不与整图测试混算。分类表只有图片数，一张图片对应一个分类标签。', '']
        for source,(groups,present) in source_classes.items():
            lines += [f'#### {source}', '',f'实际类别并集：**{len(present)}类**。','']
            absent=sorted(set(catalog[task][source])-present)
            if absent:
                lines += ['配置允许但当前该来源无样本：'+ '、'.join(absent)+'。','']
            if task=='detection' and name.startswith('crop_test/'):
                lines += ['| 类别 | 裁剪test图片数 | 裁剪test框数 |','|---|---:|---:|']
            elif task=='detection':
                lines += ['| 类别 | train整图 图片/框 | train裁剪 图片/框 | train合计 图片/框 | test 图片/框 |',
                          '|---|---:|---:|---:|---:|']
            else:
                lines += ['| 类别 | train图片数 | test图片数 | val图片数 |','|---|---:|---:|---:|']
            for category in sorted(present):
                a=groups['train'].get(category,{});b=groups['test'].get(category,{})
                if task=='detection' and name.startswith('crop_test/'):
                    lines.append(f"| {category} | {b.get('images',0)} | {b.get('objects',0)} |")
                elif task=='detection':
                    pairs=[f"{a.get(prefix+'images',0)} / {a.get(prefix+'objects',0)}" for prefix in ('original_','crop_','')]
                    pairs.append(f"{b.get('images',0)} / {b.get('objects',0)}")
                    lines.append('| '+category+' | '+' | '.join(pairs)+' |')
                else:
                    lines.append(f"| {category} | {a.get('images',0)} | {b.get('images',0)} | {groups['val'].get(category,{}).get('images',0)} |")
            lines += ['']
    lines += ['## 核对范围','', '已核对两种 JSONL 数量、图片顺序及答案一致性，样本唯一性，图片和对应 TXT 路径存在性，来源与类别范围。各 JSONL SHA256 已保存到 dataset_statistics.json。没有重新解码全部图片、逐框复核 YOLO 数值或重新执行裁剪几何验收；裁剪几何验收见历史 report.json。本次没有执行训练、推理或冒烟测试。','']
    (ROOT/'STATISTICS.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    main()

"""深度分析训练集schema,找v1.0的失分点"""
import json
from collections import Counter, defaultdict

train = []
with open(r'E:\ccks\KG\dataset-b\dataset\train.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line: continue
        train.append(json.loads(line))

# 子任务一 schema分析
t1_train = [s for s in train if 'passage' in s]
print('=== 任务一 schema分析 ===')

# relations字段结构
rel_keys = Counter()
rel_descriptions = Counter()
for s in t1_train:
    for r in s.get('relations', []):
        if isinstance(r, dict):
            for k in r.keys():
                rel_keys[k] += 1
            if 'description' in r:
                rel_descriptions[r['description']] += 1
print(f'relations keys: {dict(rel_keys)}')
print(f'前10个description模板:')
for d, c in rel_descriptions.most_common(10):
    print(f'  "{d}": {c}次')

# 任务二 schema
print('\n=== 任务二 schema分析 ===')
t2_train = [s for s in train if 'passage' not in s]
print(f'总样本: {len(t2_train)}')
type_count = Counter(s.get('type') for s in t2_train)
print(f'type分布: {dict(type_count)}')

# 各type的target_attrs字段
for t in type_count:
    samples = [s for s in t2_train if s.get('type') == t]
    print(f'\n--- {t} ({len(samples)}条) ---')
    field_count = Counter()
    for s in samples:
        for k in s.get('target_attrs', {}):
            field_count[k] += 1
    print(f'  字段: {dict(field_count)}')

# 详细看一个artifacts样本
print('\n=== artifacts样本(全字段) ===')
art_sample = next(s for s in t2_train if s.get('type') == 'artifacts')
print(json.dumps(art_sample.get('target_attrs', {}), ensure_ascii=False, indent=2)[:2000])

# 详细看一个landscape
print('\n=== landscape样本(全字段) ===')
ls_sample = next(s for s in t2_train if s.get('type') == 'landscape')
print(json.dumps(ls_sample.get('target_attrs', {}), ensure_ascii=False, indent=2)[:2000])

# 详细看一个architectural_spot
print('\n=== architectural_spot样本(全字段) ===')
ar_sample = next(s for s in t2_train if s.get('type') == 'architectural_spot')
print(json.dumps(ar_sample.get('target_attrs', {}), ensure_ascii=False, indent=2)[:2000])

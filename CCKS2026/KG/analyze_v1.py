"""分析v1.0提交文件的问题"""
import json, csv
from collections import Counter

# 加载训练集
train = []
with open(r'E:\ccks\KG\dataset-b\dataset\train.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line: continue
        train.append(json.loads(line))

# 子任务一
t1_train = [s for s in train if 'passage' in s]
with open(r'E:\ccks\KG\dataset-b\dataset\submit_v1.0.jsonl', 'r', encoding='utf-8') as f:
    submit = [json.loads(l) for l in f if l.strip()]

# 任务一分析
print('=== 任务一分析 ===')
t1_pred = {r['id']: r for r in submit if r['id'].startswith('p_')}
ents_count = [len(r.get('entities', [])) for r in t1_pred.values()]
rels_count = [len(r.get('relations', [])) for r in t1_pred.values()]
ents_train = [len(s.get('entities', [])) for s in t1_train]
rels_train = [len(s.get('relations', [])) for s in t1_train]
print(f'预测平均entities: {sum(ents_count)/len(ents_count):.1f}, 范围{min(ents_count)}-{max(ents_count)}')
print(f'训练集平均entities: {sum(ents_train)/len(ents_train):.1f}, 范围{min(ents_train)}-{max(ents_train)}')
print(f'预测平均relations: {sum(rels_count)/len(rels_count):.1f}, 范围{min(rels_count)}-{max(rels_count)}')
print(f'训练集平均relations: {sum(rels_train)/len(rels_train):.1f}, 范围{min(rels_train)}-{max(rels_train)}')

# 任务二分析
print('\n=== 任务二分析 ===')
t2_pred = {r['id']: r for r in submit if not r['id'].startswith('p_')}
t2_train = [s for s in train if 'passage' not in s]
print(f'预测条数: {len(t2_pred)}')

# 训练集type_name取值
ta_train_types = Counter()
for s in t2_train:
    for k, v in s.get('target_attrs', {}).items():
        if isinstance(v, dict):
            tn = v.get('type_name') or v.get('style_name')
            if tn: ta_train_types[(s['type'], k, tn)] += 1
print('\n训练集type_name取值Top15:')
for (t, k, tn), c in ta_train_types.most_common(15):
    print(f'  {t}.{k}={tn}: {c}次')

# 预测type_name
ta_pred_types = Counter()
for r in t2_pred.values():
    ta = r.get('target_attrs', {})
    for k, v in ta.items():
        if isinstance(v, dict):
            tn = v.get('type_name') or v.get('style_name')
            if tn: ta_pred_types[(k, tn)] += 1
print('\n预测type_name Top15:')
for (k, tn), c in ta_pred_types.most_common(15):
    print(f'  {k}={tn}: {c}次')

# 取值一致性检查
print('\n=== 任务二: 关键字段覆盖检查 ===')
for t_type in ['architectural_spot', 'artifacts', 'landscape']:
    train_count = sum(1 for s in t2_train if s.get('type') == t_type)
    pred_count = sum(1 for r in t2_pred.values()
                    if r.get('target_attrs', {}).get('architectural_type')
                    or r.get('target_attrs', {}).get('artifacts_type')
                    or r.get('target_attrs', {}).get('landscape_type'))
    # 简化统计
    pred_t = [r for r in t2_pred.values() if r.get('target_attrs', {}).get(t_type.replace('architectural_spot', 'architectural_type').replace('artifacts', 'artifacts_type').replace('landscape', 'landscape_type'))]
    print(f'  {t_type}: 训练{train_count}条, 预测有该字段{len(pred_t)}条')

# 看下几个具体预测样本
print('\n=== 任务二样本对比 ===')
import random
samples = random.sample(list(t2_pred.values()), 3)
for s in samples:
    print(f'\nID: {s["id"]}')
    print(f'target_attrs: {json.dumps(s.get("target_attrs", {}), ensure_ascii=False)[:300]}')

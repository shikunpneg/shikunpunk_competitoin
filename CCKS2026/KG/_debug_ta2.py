"""检查所有 target_attrs 的结构问题"""
import json
from collections import Counter

with open('submit_bert_vl.jsonl', 'r', encoding='utf-8') as f:
    lines = [json.loads(l) for l in f]

imgs = [l for l in lines if not l['id'].startswith('p_')]

# 检查 target_attrs 的顶层字段
top_keys_patterns = Counter()
type_name_missing = 0
nested_type = 0  # type_name 在子对象里
correct_type = 0  # type_name 在顶层

for l in imgs:
    ta = l.get('target_attrs', {})
    keys = tuple(sorted(ta.keys()))
    top_keys_patterns[keys] += 1
    
    if 'type_name' in ta:
        correct_type += 1
    else:
        type_name_missing += 1
        # 检查是否嵌套在子字段
        for k in ta:
            if isinstance(ta[k], dict) and 'type_name' in ta[k]:
                nested_type += 1
                break

print(f'图片总数: {len(imgs)}')
print(f'type_name 在顶层: {correct_type}')
print(f'type_name 缺失: {type_name_missing}')
print(f'  - 其中嵌套在子字段: {nested_type}')

print(f'\n=== 顶层字段模式 (Top-5) ===')
for keys, cnt in top_keys_patterns.most_common(10):
    print(f'  {list(keys)}: {cnt}条')

# 检查所有二级子类型
sub_type_keys = set()
for l in imgs:
    ta = l.get('target_attrs', {})
    for k in ta:
        if isinstance(ta[k], dict):
            sub_type_keys.add(k)
            sub_type_keys.update(ta[k].keys())

print(f'\n=== 子字段中出现的嵌套key ===')
for l in imgs[:3]:
    ta = l.get('target_attrs', {})
    for k, v in ta.items():
        if isinstance(v, dict):
            print(f'  {k}: {json.dumps(v, ensure_ascii=False)}')

# 看看 landscape 类
print(f'\n=== 不同类型例子 ===')
for l in imgs:
    ta = l.get('target_attrs', {})
    has_arch = 'architectural_type' in ta or 'landscape_type' in ta
    has_art = 'artifacts_type' in ta
    if has_arch:
        print(f'{l["id"]}: {json.dumps(ta, ensure_ascii=False)[:400]}')
        break

for l in imgs:
    ta = l.get('target_attrs', {})
    if 'landscape_type' in ta:
        print(f'{l["id"]}: {json.dumps(ta, ensure_ascii=False)[:400]}')
        break

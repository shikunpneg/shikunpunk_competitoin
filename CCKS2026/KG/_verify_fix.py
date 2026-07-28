"""验证修复后的格式"""
import json

with open('submit_bert_vl_fixed.jsonl', 'r', encoding='utf-8') as f:
    lines = [json.loads(l) for l in f]

imgs = [l for l in lines if not l['id'].startswith('p_')]

print('=== 修复后样本展示 ===')
for l in imgs[:5]:
    ta = l['target_attrs']
    type_name = ta.get('type_name', 'MISSING!')
    print(f'\n{l["id"]}:')
    print(f'  type_name = {type_name}')
    for k in sorted(ta.keys()):
        if k == 'visual_features':
            print(f'  {k}: [{len(ta[k])}条]')
            for vf in ta[k][:2]:
                print(f'    {json.dumps(vf, ensure_ascii=False)}')
        elif k == 'type_name':
            pass  # already printed
        else:
            print(f'  {k}: {ta[k]}')

# 按类型统计
from collections import Counter
type_counts = Counter()
key_patterns = Counter()
for l in imgs:
    ta = l['target_attrs']
    type_counts[ta.get('type_name', 'unknown')] += 1
    keys = tuple(sorted([k for k in ta if k != 'visual_features']))
    key_patterns[keys] += 1

print(f'\n=== 类型分布 ===')
for t, c in type_counts.most_common():
    print(f'  {t}: {c}')

print(f'\n=== 字段模式分布 ===')
for keys, c in key_patterns.most_common():
    print(f'  {list(keys)}: {c}')

# 检查格式审查
print()
print('=== 用 format_check 工具验证 ===')
import sys
sys.path.insert(0, 'skill/format_check')
from format_check import check_jsonl
check_jsonl('submit_bert_vl_fixed.jsonl', summary_only=False)

"""直接看 v2.2.csv 任务二实际内容"""
import csv
with open(r'E:\ccks\KG\dataset-b\dataset\submit_v2.2.csv', encoding='utf-8') as f:
    reader = csv.reader(f)
    rows = list(reader)
print(f'Total rows: {len(rows)}')

# 统计任务二 (id starts with t1/t2/t3)
t_rows = [r for r in rows if r and r[0].startswith('t')]
print(f'Task2 rows: {len(t_rows)}')

# 统计每条任务二的 visual_features 数量
import re
total_vf = 0
samples = []
for r in t_rows[:5]:
    target_attrs = r[3]
    n = len(re.findall(r'"visual_elements"', target_attrs))
    print(f'  {r[0]}: visual_elements_count={n}, target_attrs_len={len(target_attrs)}')
    if len(samples) < 3:
        samples.append((r[0], target_attrs[:300]))

print()
for sid, ta in samples:
    print(f'=== {sid} ===')
    print(f'  target_attrs: {ta}')
    print()

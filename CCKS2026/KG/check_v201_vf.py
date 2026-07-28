"""检查 v2.0.1 / v1.0 / v2.2 任务二 visual_features 实际数据"""
import json, os
from collections import Counter

def check(label, path, is_v10=False):
    if not os.path.exists(path):
        print(f'[{label}] {path} NOT EXIST')
        return
    vf_counts = []
    samples = []
    for f in os.listdir(path):
        if not f.startswith('t_'): continue
        with open(f'{path}/{f}', encoding='utf-8') as fp:
            d = json.load(fp)
        if is_v10:
            if isinstance(d, dict) and 'visual_features' in d:
                vf = d.get('visual_features', [])
            elif 'target_attrs' in d:
                vf = d['target_attrs'].get('visual_features', [])
            else:
                vf = []
        else:
            # v2.2 格式
            vf = d.get('visual_features', []) if isinstance(d, dict) else []
        vf_counts.append(len(vf))
        if len(samples) < 3:
            samples.append((f, d, len(vf)))
    if vf_counts:
        avg = sum(vf_counts)/len(vf_counts)
        print(f'[{label}] {len(vf_counts)} files, vf avg={avg:.1f}, min={min(vf_counts)}, max={max(vf_counts)}')
        print(f'  分布: {sorted(Counter(vf_counts).items())}')
        for f, d, n in samples:
            print(f'  {f}: vf={n}')
    else:
        print(f'[{label}] empty')

check('v1.0 cache', r'E:\ccks\KG\cache_b_v10', is_v10=True)
print()
check('v2.2 cache', r'E:\ccks\KG\cache_b_v22', is_v10=False)
print()
# 直接看 v2.2.csv 实际数据
print('=== v2.2.csv 任务二前3条 ===')
with open(r'E:\ccks\KG\dataset-b\dataset\submit_v2.2.csv', encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i < 1: continue  # skip header
        if i > 3: break
        parts = line.rstrip().split('","')
        if len(parts) >= 4:
            id_ = parts[0].strip('"')
            ta = parts[3].rstrip('"')
            # 找visual_features数量
            import re
            vf_matches = re.findall(r'"visual_elements":\s*"', ta)
            print(f'  {id_}: vf in target_attrs ≈ {len(vf_matches)}')

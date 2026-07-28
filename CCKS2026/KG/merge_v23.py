"""v2.3 混合方案 - 任务一 v1.0 + 任务二 v2.2

任务一 (60%): v1.0 cache - 21.2实体+7.7关系（已稳定）
任务二 (40%): v2.2 cache - 5.0vf+真实type（更准）

合并生成 submit_v2.3.csv
"""
import os, json, csv
from collections import Counter

BASE = r"E:\ccks\KG"
TEST_PATH = f"{BASE}/dataset-b/dataset/test_b.jsonl"
V10_CACHE = f"{BASE}/cache_b_v10"
V22_CACHE = f"{BASE}/cache_b_v22"
OUT_CSV = f"{BASE}/dataset-b/dataset/submit_v2.3.csv"
OUT_JSONL = f"{BASE}/dataset-b/dataset/submit_v2.3.jsonl"
VERSION = "v2.3"

# 加载测试集
test = []
with open(TEST_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line.strip())
        if d: test.append(d)
print(f"[Test] {len(test)} 条", flush=True)

# 合并
results = []
stats = {'p_v10': 0, 'p_v20': 0, 't_v22': 0, 't_v10': 0, 't_other': 0,
         'p_ents': 0, 'p_rels': 0, 't_vf': 0}

for s in test:
    pid = s['id']
    is_passage = 'passage' in s

    if is_passage:
        # 任务一: 优先 v1.0
        v10 = f"{V10_CACHE}/{pid}.json"
        v22 = f"{V22_CACHE}/{pid}.json"
        ents, rels = [], []

        if os.path.exists(v10):
            with open(v10, 'r', encoding='utf-8') as f:
                d = json.load(f)
            ents = d.get('entities', [])
            rels = d.get('relations', [])
            stats['p_v10'] += 1
        elif os.path.exists(v22):
            with open(v22, 'r', encoding='utf-8') as f:
                d = json.load(f)
            ents = d.get('entities', [])
            rels = d.get('relations', [])
            stats['p_v20'] += 1

        stats['p_ents'] += len(ents)
        stats['p_rels'] += len(rels)
        results.append({'id': pid, 'entities': ents, 'relations': rels, 'target_attrs': {}})
    else:
        # 任务二: 优先 v2.2 (5个vf+真实type)
        v22 = f"{V22_CACHE}/{pid}.json"
        v10 = f"{V10_CACHE}/{pid}.json"
        attrs = {}

        if os.path.exists(v22):
            with open(v22, 'r', encoding='utf-8') as f:
                d = json.load(f)
            # v2.2 格式可能是 {'artifacts_type':..., 'visual_features':...} 或 {'target_attrs':...}
            if 'target_attrs' in d:
                attrs = d['target_attrs']
            else:
                attrs = {k: v for k, v in d.items() if k != 'id'}
            stats['t_v22'] += 1
        elif os.path.exists(v10):
            with open(v10, 'r', encoding='utf-8') as f:
                d = json.load(f)
            attrs = {k: v for k, v in d.items() if k != 'id'}
            stats['t_v10'] += 1
        else:
            stats['t_other'] += 1

        # 统计 vf
        if isinstance(attrs, dict) and 'visual_features' in attrs:
            stats['t_vf'] += len(attrs['visual_features'])

        results.append({'id': pid, 'entities': [], 'relations': [], 'target_attrs': attrs})

# 写JSONL
with open(OUT_JSONL, 'w', encoding='utf-8') as f:
    for r in results:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

# 写CSV
with open(OUT_CSV, 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f, quoting=csv.QUOTE_ALL)
    w.writerow(['id', 'entities', 'relations', 'target_attrs'])
    for r in results:
        w.writerow([r['id'],
                    json.dumps(r['entities'], ensure_ascii=False),
                    json.dumps(r['relations'], ensure_ascii=False),
                    json.dumps(r['target_attrs'], ensure_ascii=False)])

print(f"\n=== {VERSION} 混合方案完成 ===")
print(f"  任务一: v1.0用{stats['p_v10']}, v2.2用{stats['p_v20']}")
print(f"  任务一: 总实体{stats['p_ents']} (avg={stats['p_ents']/200:.1f})")
print(f"  任务一: 总关系{stats['p_rels']} (avg={stats['p_rels']/200:.1f})")
print(f"  任务二: v2.2用{stats['t_v22']}, v1.0用{stats['t_v10']}, 其他{stats['t_other']}")
print(f"  任务二: 总visual_features={stats['t_vf']} (avg={stats['t_vf']/202:.1f})")
print(f"  文件: {OUT_CSV}")
print(f"  文件: {OUT_JSONL}")

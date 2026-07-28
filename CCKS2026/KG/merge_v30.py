"""v3.0 混合方案 - entities(BERT) + relations(v1.0) + target_attrs(v2.2)"""
import os, json, csv
from collections import Counter

BASE = r"E:\ccks\KG"
TEST_PATH = f"{BASE}/dataset-b/dataset/test_b.jsonl"
V30_CACHE = f"{BASE}/cache_b_v30"  # BERT entities + v1.0 relations
V22_CACHE = f"{BASE}/cache_b_v22"  # t1/t2/t3 target_attrs
OUT_CSV = f"{BASE}/dataset-b/dataset/submit_v3.0.csv"
OUT_JSONL = f"{BASE}/dataset-b/dataset/submit_v3.0.jsonl"

test = []
with open(TEST_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line.strip())
        if d: test.append(d)
print(f"[Test] {len(test)} 条", flush=True)

results = []
stats = {'p_v30': 0, 'p_other': 0, 't_v22': 0, 't_other': 0,
         'p_ents': 0, 'p_rels': 0, 't_vf': 0}

for s in test:
    pid = s['id']
    is_passage = 'passage' in s

    if is_passage:
        v30 = f"{V30_CACHE}/{pid}.json"
        ents, rels = [], []
        if os.path.exists(v30):
            with open(v30, 'r', encoding='utf-8') as f:
                d = json.load(f)
            ents = d.get('entities', [])
            rels = d.get('relations', [])
            stats['p_v30'] += 1
        else:
            stats['p_other'] += 1
        stats['p_ents'] += len(ents)
        stats['p_rels'] += len(rels)
        results.append({'id': pid, 'entities': ents, 'relations': rels, 'target_attrs': {}})
    else:
        v22 = f"{V22_CACHE}/{pid}.json"
        attrs = {}
        if os.path.exists(v22):
            with open(v22, 'r', encoding='utf-8') as f:
                d = json.load(f)
            if 'target_attrs' in d:
                attrs = d['target_attrs']
            else:
                attrs = {k: v for k, v in d.items() if k != 'id'}
            stats['t_v22'] += 1
        else:
            stats['t_other'] += 1
        if isinstance(attrs, dict) and 'visual_features' in attrs:
            stats['t_vf'] += len(attrs['visual_features'])
        results.append({'id': pid, 'entities': [], 'relations': [], 'target_attrs': attrs})

# 写 JSONL
with open(OUT_JSONL, 'w', encoding='utf-8') as f:
    for r in results:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

# 写 CSV
with open(OUT_CSV, 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f, quoting=csv.QUOTE_ALL)
    w.writerow(['id', 'entities', 'relations', 'target_attrs'])
    for r in results:
        w.writerow([r['id'],
                    json.dumps(r['entities'], ensure_ascii=False),
                    json.dumps(r['relations'], ensure_ascii=False),
                    json.dumps(r['target_attrs'], ensure_ascii=False)])

print(f"\n=== v3.0 混合方案完成 ===")
print(f"  任务一: v30用{stats['p_v30']}, 其他{stats['p_other']}")
print(f"  任务一: 总实体{stats['p_ents']} (avg={stats['p_ents']/200:.1f})")
print(f"  任务一: 总关系{stats['p_rels']} (avg={stats['p_rels']/200:.1f})")
print(f"  任务二: v2.2用{stats['t_v22']}, 其他{stats['t_other']}")
print(f"  任务二: 总visual_features={stats['t_vf']} (avg={stats['t_vf']/202:.1f})")
print(f"  文件: {OUT_CSV}")
print(f"  文件: {OUT_JSONL}")

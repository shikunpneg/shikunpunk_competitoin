"""B榜 v2.0 合并脚本 - 生成 submit_v2.0.csv / submit_v2.0.jsonl

合并 cache_b_v20/ 下的所有预测结果, 按 test_b.jsonl 顺序输出
"""
import os, json, csv
from collections import OrderedDict

BASE = r"E:\ccks\KG"
TEST_PATH = f"{BASE}/dataset-b/dataset/test_b.jsonl"
CACHE_DIR = f"{BASE}/cache_b_v20"
OUT_CSV = f"{BASE}/dataset-b/dataset/submit_v2.0.csv"
OUT_JSONL = f"{BASE}/dataset-b/dataset/submit_v2.0.jsonl"
VERSION = "v2.0"

# 加载测试集 (保持顺序)
test = []
with open(TEST_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line.strip())
        if d: test.append(d)
print(f"[Test] {len(test)} 条", flush=True)

# 合并结果
results = []
stats = {'p_count': 0, 'p_ents': 0, 't_count': 0, 't_with_attrs': 0}
for s in test:
    pid = s['id']
    cf = f"{CACHE_DIR}/{pid}.json"
    if os.path.exists(cf):
        with open(cf, 'r', encoding='utf-8') as f:
            d = json.load(f)
        if 'entities' in d:
            ents = d.get('entities', [])
            rels = d.get('relations', [])
            results.append({
                'id': pid,
                'entities': ents,
                'relations': rels,
                'target_attrs': {}
            })
            stats['p_count'] += 1
            stats['p_ents'] += len(ents)
        else:
            ta = d.get('target_attrs', {})
            results.append({
                'id': pid,
                'entities': [],
                'relations': [],
                'target_attrs': ta
            })
            stats['t_count'] += 1
            if ta: stats['t_with_attrs'] += 1
    else:
        results.append({
            'id': pid,
            'entities': [],
            'relations': [],
            'target_attrs': {}
        })

# 写JSONL
with open(OUT_JSONL, 'w', encoding='utf-8') as f:
    for r in results:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

# 写CSV
with open(OUT_CSV, 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f, quoting=csv.QUOTE_ALL)
    w.writerow(['id', 'entities', 'relations', 'target_attrs'])
    for r in results:
        w.writerow([
            r['id'],
            json.dumps(r['entities'], ensure_ascii=False),
            json.dumps(r['relations'], ensure_ascii=False),
            json.dumps(r['target_attrs'], ensure_ascii=False),
        ])

print(f"\n=== {VERSION} 提交生成完成 ===", flush=True)
print(f"  文件: {OUT_CSV}", flush=True)
print(f"  文件: {OUT_JSONL}", flush=True)
print(f"  任务一: {stats['p_count']}条, 总实体{stats['p_ents']}, avg={stats['p_ents']/max(1,stats['p_count']):.1f}", flush=True)
print(f"  任务二: {stats['t_count']}条, 有attrs={stats['t_with_attrs']}", flush=True)
print(f"  顺序: 与 test_b.jsonl 完全一致", flush=True)

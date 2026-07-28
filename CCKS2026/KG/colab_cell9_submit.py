# ================== Cell 9: 合并 + 生成提交文件 ==================
import json, csv, os

# 合并所有结果
all_results = []
for s in test_samples:
    pid = s['id']
    if pid in t1_results:
        d = t1_results[pid]
        all_results.append({
            "id": pid,
            "entities": d.get("entities", []) or [],
            "relations": d.get("relations", []) or [],
            "target_attrs": {}
        })
    elif pid in t2_results:
        all_results.append({
            "id": pid,
            "entities": [],
            "relations": [],
            "target_attrs": t2_results[pid] or {}
        })
    else:
        all_results.append({"id": pid, "entities": [], "relations": [], "target_attrs": {}})

# 写CSV
with open(OUTPUT_CSV, 'w', encoding='utf-8', newline='') as f:
    writer = csv.writer(f, quoting=csv.QUOTE_ALL)
    writer.writerow(['id', 'entities', 'relations', 'target_attrs'])
    for r in all_results:
        writer.writerow([
            r['id'],
            json.dumps(r['entities'], ensure_ascii=False),
            json.dumps(r['relations'], ensure_ascii=False),
            json.dumps(r['target_attrs'], ensure_ascii=False) if r['target_attrs'] else ''
        ])

# 写JSONL
with open(OUTPUT_JSONL, 'w', encoding='utf-8') as f:
    for r in all_results:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

# 统计
t1_count = sum(1 for r in all_results if r['id'].startswith('p_'))
t2_count = sum(1 for r in all_results if not r['id'].startswith('p_'))
ents_avg = sum(len(r['entities']) for r in all_results) / max(t1_count, 1)
rels_avg = sum(len(r['relations']) for r in all_results) / max(t1_count, 1)
t2_ok = sum(1 for r in all_results if r['target_attrs'] and any(k in r['target_attrs'] for k in ['architectural_type','artifacts_type','landscape_type']))

print(f"\n=== 提交文件已生成 ===")
print(f"CSV: {OUTPUT_CSV}")
print(f"JSONL: {OUTPUT_JSONL}")
print(f"\n任务一: {t1_count}条, 平均entities={ents_avg:.1f}, 平均relations={rels_avg:.1f}")
print(f"任务二: {t2_count}条, 成功{t2_ok}条 ({100*t2_ok/max(t2_count,1):.1f}%)")
print(f"总计: {len(all_results)}条")

# 验证顺序
test_ids = [s['id'] for s in test_samples]
out_ids = [r['id'] for r in all_results]
print(f"\n顺序匹配test_b.jsonl: {test_ids == out_ids}")

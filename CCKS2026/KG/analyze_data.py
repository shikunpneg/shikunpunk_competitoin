"""CCKS 数据分析"""
import json, statistics
from collections import Counter

train, test = [], []
with open("E:/ccks/KG/dataset/train.jsonl", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        if d: train.append(d)

with open("E:/ccks/KG/dataset/test_a.jsonl", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        if d: test.append(d)

print(f"训练集: {len(train)} 条")
print(f"测试集: {len(test)} 条")

p_train = [d for d in train if "passage" in d]
p_test = [d for d in test if "passage" in d]
img_train = [d for d in train if "passage" not in d]
img_test = [d for d in test if "passage" not in d]
print(f"  含passage(文本任务): train={len(p_train)}, test={len(p_test)}")
print(f"  含image(图片任务):   train={len(img_train)}, test={len(img_test)}")

# === 文本长度 ===
lens = [len(d["passage"]) for d in p_train]
print(f"\n[文本长度(字符)] 最短={min(lens)} 最长={max(lens)} 平均={statistics.mean(lens):.0f} 中位数={statistics.median(lens):.0f}")
for lo, hi, label in [(0,500,"0-500"),(500,1000,"500-1k"),(1000,2000,"1k-2k"),(2000,3000,"2k-3k"),(3000,99999,"3k+")]:
    n = sum(1 for l in lens if lo <= l < hi)
    print(f"  {label}: {n}条 ({n/len(lens)*100:.0f}%)")

# === 实体分析 ===
ent_counts = [len(d.get("entities", [])) for d in p_train]
all_entities = set()
for d in p_train:
    for e in d.get("entities", []):
        all_entities.add(e)
print(f"\n[实体] 每文本: 最少={min(ent_counts)} 最多={max(ent_counts)} 平均={statistics.mean(ent_counts):.1f}")
print(f"  去重后实体总数: {len(all_entities)}")
# 实体长度分布
ent_lens = [len(e) for e in all_entities]
print(f"  实体名长度: 最短={min(ent_lens)} 最长={max(ent_lens)} 平均={statistics.mean(ent_lens):.1f}")

# === 关系分析 ===
rel_counts = [len(d.get("relations", [])) for d in p_train]
all_rels = []
for d in p_train:
    for r in d.get("relations", []):
        all_rels.append(r.get("description", ""))
print(f"\n[关系] 每文本: 最少={min(rel_counts)} 最多={max(rel_counts)} 平均={statistics.mean(rel_counts):.1f}")

# 关系描述(relation type) 分布
rel_desc_counts = Counter(all_rels)
print(f"\n  关系描述去重数: {len(rel_desc_counts)}")
print("  出现最多的关系类型(top 20):")
for desc, n in rel_desc_counts.most_common(20):
    print(f"    [{desc}] {n}次")

# === 是否有属性标签（description是否标准化） ===
unique_subjs = set()
unique_objs = set()
for d in p_train:
    for r in d.get("relations", []):
        unique_subjs.add(r.get("subject",""))
        unique_objs.add(r.get("object",""))
print(f"\n[主体/客体] 唯一subject={len(unique_subjs)} 唯一object={len(unique_objs)}")

# === 测试集分析 ===
p_test_lens = [len(d.get("passage","")) for d in p_test]
if p_test_lens:
    print(f"\n[测试集文本] {len(p_test)}条, 长度: 最短={min(p_test_lens)} 最长={max(p_test_lens)} 平均={statistics.mean(p_test_lens):.0f}")

# === 空文本/特殊样本 ===
empty = [d for d in p_train if not d["passage"].strip()]
no_ents = [d for d in p_train if not d.get("entities")]
no_rels = [d for d in p_train if not d.get("relations")]
print(f"\n[异常样本] 空文本={len(empty)} 无实体={len(no_ents)} 无关系={len(no_rels)}")

"""分析训练集关系模式 - 远程监督式参照表"""
import json
from collections import Counter

with open('dataset/train.jsonl', encoding='utf-8') as f:
    lines = f.readlines()

all_relations = []
for line in lines:
    d = json.loads(line)
    for r in d.get('relations', []):
        all_relations.append(r)

print(f"总关系数: {len(all_relations)}")
print()

# ======== 1. 高频关系谓词 ========
desc_counter = Counter()
for r in all_relations:
    desc_counter[r['description']] += 1

print("=== 高频关系谓词 Top 50 ===")
for desc, cnt in desc_counter.most_common(50):
    print(f"  「{desc}」: {cnt}次")
print()

# ======== 2. 关系谓词长度分析 ========
desc_lengths = [len(r['description']) for r in all_relations]
print(f"=== 关系描述长度分布 ===")
print(f"  最短: {min(desc_lengths)}字, 最长: {max(desc_lengths)}字, 平均: {sum(desc_lengths)/len(desc_lengths):.1f}字")
# 分组
for bucket in [(1,5),(6,10),(11,15),(16,20),(21,30),(31,50),(51,100)]:
    cnt = sum(1 for x in desc_lengths if bucket[0] <= x <= bucket[1])
    if cnt > 0:
        print(f"  {bucket[0]}-{bucket[1]}字: {cnt}个 ({cnt/len(desc_lengths)*100:.1f}%)")
print()

# ======== 3. 关系谓词最常见的单字/双字开头（寻找核心动词模式）=======
first2_counter = Counter()
first1_counter = Counter()
for r in all_relations:
    d = r['description']
    if len(d) >= 1:
        first1_counter[d[0]] += 1
    if len(d) >= 2:
        first2_counter[d[:2]] += 1

print("=== 关系谓词首字 Top 30 ===")
for w, cnt in first1_counter.most_common(30):
    print(f"  「{w}」: {cnt}次")
print()

print("=== 关系谓词前2字 Top 30 ===")
for w, cnt in first2_counter.most_common(30):
    print(f"  「{w}」: {cnt}次")
print()

# ======== 4. 短谓词（<=8字）中最有价值的核心关系词 ========
short_descs = [r['description'] for r in all_relations if len(r['description']) <= 8]
short_counter = Counter(short_descs)
print(f"=== 核心短谓词（<=8字）Top 40 ===")
for desc, cnt in short_counter.most_common(40):
    print(f"  「{desc}」: {cnt}次")
print()

# ======== 5. 关系中的"结构模式"分析 ========
# 常见语法结构: 位于 + 地名, 是 + 名词短语, 始建于 + 时间, 属于 + 类别, 包含 + 事物
structure_patterns = {
    "处所关系（位于/坐落于/地处）": [],
    "判断关系（是/属于/为）": [],
    "时间关系（始建于/创建于/建于）": [],
    "领属关系（的/拥有/包含/包括）": [],
    "因果关系（导致/引发/产生）": [],
    "目的关系（为了/旨在）": [],
    "其他短谓词": []
}

for desc, cnt in desc_counter.items():
    if len(desc) <= 10:
        if any(kw in desc for kw in ['位于', '坐落', '地处', '地处', '在']):
            structure_patterns["处所关系（位于/坐落于/地处）"].append((desc, cnt))
        elif any(kw in desc for kw in ['是', '属于', '为', '即']):
            structure_patterns["判断关系（是/属于/为）"].append((desc, cnt))
        elif any(kw in desc for kw in ['始建', '创建', '建于', '成于', '源于', '始于', '于']):
            structure_patterns["时间关系（始建于/创建于/建于）"].append((desc, cnt))
        elif any(kw in desc for kw in ['的', '拥有', '包含', '包括', '有']):
            structure_patterns["领属关系（的/拥有/包含/包括）"].append((desc, cnt))
        elif any(kw in desc for kw in ['导致', '引发', '产生', '造成']) :
            structure_patterns["因果关系（导致/引发/产生）"].append((desc, cnt))
        elif any(kw in desc for kw in ['为了', '旨在', '以便']) :
            structure_patterns["目的关系（为了/旨在）"].append((desc, cnt))
        else:
            structure_patterns["其他短谓词"].append((desc, cnt))

print("=== 关系语义结构分类 ===")
for cat, items in structure_patterns.items():
    if items:
        sorted_items = sorted(items, key=lambda x: -x[1])[:10]
        print(f"\n{cat}:")
        for desc, cnt in sorted_items:
            print(f"  「{desc}」({cnt}次)")
print()

# ======== 6. 每段的关系密度 ========
rel_counts = []
entity_counts = []
for line in lines:
    d = json.loads(line)
    ents = d.get('entities', [])
    rels = d.get('relations', [])
    entity_counts.append(len(ents))
    rel_counts.append(len(rels))

print(f"=== 关系密度 ===")
print(f"  平均每段实体数: {sum(entity_counts)/len(entity_counts):.1f}")
print(f"  平均每段关系数: {sum(rel_counts)/len(rel_counts):.1f}")
print(f"  平均每实体关系数: {sum(rel_counts)/sum(entity_counts):.2f}")
# 关系 vs 实体 的比值分布
ratios = [r/max(e,1) for e,r in zip(entity_counts, rel_counts)]
print(f"  关系/实体比: 平均={sum(ratios)/len(ratios):.2f}, 最小={min(ratios):.2f}, 最大={max(ratios):.2f}")
print()

# ======== 7. 关系类型样本采集 ========
print("=== 各结构类型的关系示例 ===")
sample_relations = all_relations[:50]
for i, r in enumerate(sample_relations):
    subj, desc, obj = r['subject'], r['description'], r['object']
    print(f"  {subj} --{desc}--> {obj}")

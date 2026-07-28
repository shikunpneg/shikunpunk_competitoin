"""调试提交文件质量"""
import json

# 看提交的 submit_bert_vl.jsonl
with open('submit_bert_vl.jsonl', 'r', encoding='utf-8') as f:
    lines = [json.loads(l) for l in f]

# 跟本地 submit_bert.jsonl 对比 passage 部分
with open('submit_bert.jsonl', 'r', encoding='utf-8') as f:
    bert_lines = {json.loads(l)['id']: json.loads(l) for l in f}

print('=== submit_bert_vl.jsonl vs submit_bert.jsonl (passage 对比) ===')
diff_ents = diff_rels = 0
for l in lines:
    if l['id'].startswith('p_'):
        bid = l['id']
        if bid in bert_lines:
            b = bert_lines[bid]
            if l.get('entities') != b.get('entities'):
                diff_ents += 1
            if len(l.get('relations', [])) != len(b.get('relations', [])):
                diff_rels += 1

print(f'entities 不同的 passage: {diff_ents}/200')
print(f'relations 数量不同的 passage: {diff_rels}/200')

empty_ents = sum(1 for l in lines if l['id'].startswith('p_') and not l.get('entities'))
empty_rels = sum(1 for l in lines if l['id'].startswith('p_') and not l.get('relations'))
print(f'passage 空entities: {empty_ents}, 空relations: {empty_rels}')

print()
print('=== 提交 vs 训练集 实体/关系分布 ===')
with open('dataset/train.jsonl', 'r', encoding='utf-8') as f:
    train_lines = [json.loads(l) for l in f]
train_p = [l for l in train_lines if l.get('passage')]
train_e = [len(l.get('entities', [])) for l in train_p]
train_r = [len(l.get('relations', [])) for l in train_p]
sub_e_passage = [len(l.get('entities', [])) for l in lines if l['id'].startswith('p_')]
sub_r_passage = [len(l.get('relations', [])) for l in lines if l['id'].startswith('p_')]

print(f'{"":20s} {"训练集":>10s} {"提交文件":>10s}')
print(f'{"条目数":20s} {len(train_p):>10d} {len(sub_e_passage):>10d}')
print(f'{"实体均值":20s} {sum(train_e)/len(train_e):>10.1f} {sum(sub_e_passage)/len(sub_e_passage):>10.1f}')
print(f'{"实体中位数":20s} {sorted(train_e)[len(train_e)//2]:>10d} {sorted(sub_e_passage)[len(sub_e_passage)//2]:>10d}')
print(f'{"关系均值":20s} {sum(train_r)/len(train_r):>10.1f} {sum(sub_r_passage)/len(sub_r_passage):>10.1f}')
print(f'{"关系中位数":20s} {sorted(train_r)[len(train_r)//2]:>10d} {sorted(sub_r_passage)[len(sub_r_passage)//2]:>10d}')

# ID顺序
print()
print('=== ID 顺序检查 ===')
with open('dataset-b/dataset/test_b.jsonl', 'r', encoding='utf-8') as f:
    ref_ids = [json.loads(l)['id'] for l in f]
sub_ids = [l['id'] for l in lines]
misaligned = sum(1 for i, (r, s) in enumerate(zip(ref_ids, sub_ids)) if r != s)
print(f'ID不对齐数: {misaligned}')

# 图片target_attrs结构检查
print()
imgs = [l for l in lines if not l['id'].startswith('p_')]
print(f'图片条目: {len(imgs)}')
print(f'有 target_attrs: {sum(1 for l in imgs if l.get("target_attrs"))}')
print(f'图片有entities: {sum(1 for l in imgs if l.get("entities"))}')
print(f'图片有relations: {sum(1 for l in imgs if l.get("relations"))}')

print()
print('=== target_attrs 结构（前10个图片） ===')
for l in imgs[:10]:
    ta = l.get('target_attrs', {})
    if not ta:
        print(f'  {l["id"]}: 空target_attrs')
        continue
    type_name = ta.get('type_name', 'N/A')
    visual = ta.get('visual_features', [])
    sub_type = ta.get('artifacts_type') or ta.get('architectural_type') or ta.get('landscape_type', 'N/A')
    print(f'  {l["id"]}: type={type_name}, sub_type={sub_type}, visual_features={len(visual)}条')
    if visual:
        print(f'    前3: {json.dumps(visual[:3], ensure_ascii=False)}')

# passage entities实际内容抽样
print()
print('=== passage 实体/关系抽样（关系最少的5条） ===')
sorted_p = sorted([l for l in lines if l['id'].startswith('p_')], key=lambda x: len(x.get('relations', [])))
for l in sorted_p[:5]:
    e = l.get('entities', [])
    r = l.get('relations', [])
    print(f'  {l["id"]}: entities={len(e)}, relations={len(r)}')
    print(f'    实体: {json.dumps(e, ensure_ascii=False)}')
    print(f'    关系: {json.dumps(r[:3], ensure_ascii=False)}')

# 检查有没有字段缺失
print()
print('=== 字段完整性检查 ===')
missing_fields = {'entities': 0, 'relations': 0, 'target_attrs': 0}
for l in lines:
    for f in missing_fields:
        if f not in l:
            missing_fields[f] += 1
for k, v in missing_fields.items():
    print(f'  缺少"{k}"字段: {v}条')

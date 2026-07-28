"""VL 质量分析报告"""
import json
import sys
from collections import Counter

# 设置输出编码
sys.stdout.reconfigure(encoding='utf-8')

# 原始 VL 结果（正确格式）
with open('submit_bert_vl_original.jsonl', 'r', encoding='utf-8') as f:
    pred = [json.loads(l) for l in f if l.strip()]
pred_imgs = [p for p in pred if not p['id'].startswith('p_')]

# 训练集 gold
with open('dataset-b/dataset/train.jsonl', 'r', encoding='utf-8') as f:
    train = [json.loads(l) for l in f if l.strip()]
gold_imgs = [t for t in train if 'passage' not in t]

print("=" * 70)
print("VL target_attrs 质量分析报告")
print("=" * 70)

# 1. type_name 分类对比
print("\n【1】type_name 分类分布对比")
print("-" * 50)

def get_type_name(ta):
    for key in ['architectural_type', 'artifacts_type', 'landscape_type']:
        if key in ta and isinstance(ta[key], dict):
            return key, ta[key].get('type_name', '?'), ta[key].get('sub_type', '')
    return None, None, None

pred_types = Counter()
gold_types = Counter()
for p in pred_imgs:
    _, tn, _ = get_type_name(p['target_attrs'])
    if tn: pred_types[tn] += 1
for g in gold_imgs:
    _, tn, _ = get_type_name(g['target_attrs'])
    if tn: gold_types[tn] += 1

print(f"VL 预测 ({len(pred_imgs)} 条)  Top 12:")
for t, c in pred_types.most_common(12):
    print(f"  {t}: {c}")
print(f"\n训练集 Gold ({len(gold_imgs)} 条) Top 12:")
for t, c in gold_types.most_common(12):
    print(f"  {t}: {c}")

overlap = set(pred_types.keys()) & set(gold_types.keys())
only_vl = set(pred_types.keys()) - set(gold_types.keys())
only_gold = set(gold_types.keys()) - set(pred_types.keys())
print(f"\n重叠类别: {len(overlap)}/{len(set(gold_types))}")
print(f"VL 独有(可能不合理): {only_vl}")
print(f"Gold 独有(被遗漏): {only_gold}")

# 2. sub_type 分析
print("\n【2】sub_type 质量分析")
print("-" * 50)

# 统计 VL 中对不上 gold type_names 的条目数
vl_wrong_type = 0
for p in pred_imgs:
    _, tn, _ = get_type_name(p['target_attrs'])
    if tn and tn not in gold_types:
        vl_wrong_type += 1
print(f"VL中type_name不在gold列表的数量: {vl_wrong_type}/{len(pred_imgs)}")

# 3. visual_features 对比
print("\n【3】visual_features 详细对比")
print("-" * 50)

def analyze_vf(imgs):
    elements = Counter()
    features = Counter()
    vf_counts = []
    for p in imgs:
        ta = p['target_attrs']
        vf = ta.get('visual_features', [])
        if isinstance(vf, list):
            vf_counts.append(len(vf))
            for item in vf:
                if isinstance(item, dict):
                    if item.get('visual_elements'):
                        elements[item['visual_elements']] += 1
                    if item.get('specific_feature'):
                        features[item['specific_feature']] += 1
    print(f"  平均条数: {sum(vf_counts)/len(vf_counts):.1f} (min={min(vf_counts)}, max={max(vf_counts)})")
    print(f"  visual_elements 类型数: {len(elements)}")
    print(f"  specific_feature 类型数: {len(features)}")
    print(f"  visual_elements Top10: {dict(elements.most_common(10))}")
    print(f"  specific_feature Top15: {dict(features.most_common(15))}")
    return features

print("VL visual_features:")
vl_feats = analyze_vf(pred_imgs)
print("\nGold visual_features:")
gold_feats = analyze_vf(gold_imgs)

# 4. 格式兼容性
print("\n【4】格式兼容性")
print("-" * 50)
# 检查 VL 是否每个条目都符合 gold 的结构期望
format_ok = 0
format_issues = []
for p in pred_imgs:
    ta = p['target_attrs']
    t = p.get('type', '')
    # test_b 的 type 用 id 前缀判断
    pid_prefix = p['id'].split('_')[0]
    if pid_prefix == 't1':
        if 'architectural_type' in ta and isinstance(ta['architectural_type'], dict):
            format_ok += 1
        else:
            format_issues.append(p['id'])
    elif pid_prefix == 't2':
        if 'artifacts_type' in ta and isinstance(ta['artifacts_type'], dict):
            format_ok += 1
        else:
            format_issues.append(p['id'])
    elif pid_prefix == 't3':
        if 'landscape_type' in ta and isinstance(ta['landscape_type'], dict):
            format_ok += 1
        else:
            format_issues.append(p['id'])
    else:
        format_issues.append(p['id'])

print(f"格式完全正确: {format_ok}/{len(pred_imgs)}")
if format_issues:
    print(f"格式问题样本: {format_issues[:5]}")

# 5. architectural_style 分析
print("\n【5】architectural_style / landscape_style")
print("-" * 50)
vl_dict_style = 0
vl_list_style = 0
gold_dict_style = 0
gold_list_style = 0
for p in pred_imgs:
    ta = p['target_attrs']
    for key in ['architectural_style', 'landscape_style']:
        if key in ta:
            if isinstance(ta[key], list): vl_list_style += 1
            elif isinstance(ta[key], dict): vl_dict_style += 1
for g in gold_imgs:
    ta = g['target_attrs']
    for key in ['architectural_style', 'landscape_style']:
        if key in ta:
            if isinstance(ta[key], list): gold_list_style += 1
            elif isinstance(ta[key], dict): gold_dict_style += 1

print(f"Architectural_style/landscape_style 格式:")
print(f"  VL: dict={vl_dict_style}, list={vl_list_style}")
print(f"  Gold: dict={gold_dict_style}, list={gold_list_style}")

# 6. 问题条目诊断
print("\n【6】典型问题条目")
print("-" * 50)
# VL中type_name是"高楼大厦"的
bad_subtypes = ['高楼大厦', '宫殿']
bad_items = [p for p in pred_imgs if get_type_name(p['target_attrs'])[2] in bad_subtypes]
print(f"sub_type为'{bad_subtypes}'的条目: {len(bad_items)}/{len(pred_imgs)}")
for p in bad_items[:3]:
    print(f"  {p['id']}: ta={json.dumps(p['target_attrs'], ensure_ascii=False)[:100]}")

# specific_feature 太泛化的
generic_feats = ['细腻', '圆润', '立体', '朴素', '精致', '古典', '端庄']
vl_generic_count = 0
for p in pred_imgs:
    ta = p['target_attrs']
    vf = ta.get('visual_features', [])
    if isinstance(vf, list):
        for item in vf:
            if isinstance(item, dict):
                sf = item.get('specific_feature', '')
                if sf in generic_feats:
                    vl_generic_count += 1
                    break
print(f"\n含泛化specific_feature({generic_feats})的条目: {vl_generic_count}/{len(pred_imgs)}")

print("\n" + "=" * 70)
print("结论总结")
print("=" * 70)

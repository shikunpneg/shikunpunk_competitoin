"""分析 VL target_attrs 质量和训练集 gold 的差距"""
import json
from collections import Counter

# 1. 加载原始 VL 结果（正确格式）
with open('submit_bert_vl_original.jsonl', 'r', encoding='utf-8') as f:
    pred = [json.loads(l) for l in f if l.strip()]
pred_imgs = [p for p in pred if not p['id'].startswith('p_')]

# 2. 加载训练集 gold
with open('dataset-b/dataset/train.jsonl', 'r', encoding='utf-8') as f:
    train = [json.loads(l) for l in f if l.strip()]
gold_imgs = [t for t in train if 'passage' not in t]

print("=" * 70)
print("VL 输出 vs 训练集 Gold 对比分析")
print("=" * 70)

# ===== A. 类型分布对比 =====
print("\n--- A. 类型分布对比 ---")
pred_types = Counter()
for p in pred_imgs:
    ta = p['target_attrs']
    for key in ['architectural_type', 'artifacts_type', 'landscape_type']:
        if key in ta and isinstance(ta[key], dict):
            pred_types[ta[key].get('type_name', 'unknown')] += 1
            break

gold_types = Counter()
for g in gold_imgs:
    ta = g['target_attrs']
    for key in ['architectural_type', 'artifacts_type', 'landscape_type']:
        if key in ta and isinstance(ta[key], dict):
            gold_types[ta[key].get('type_name', 'unknown')] += 1
            break

print("VL 预测 type_name 分布 (Top 15):")
for t, c in pred_types.most_common(15):
    print(f"  {t}: {c}")
print(f"\n训练集 Gold type_name 分布 (Top 15):")
for t, c in gold_types.most_common(15):
    print(f"  {t}: {c}")

# ===== B. sub_type 多样性 =====
print("\n--- B. sub_type 多样性对比 ---")
def get_sub_types(imgs):
    st = []
    for p in imgs:
        ta = p['target_attrs']
        for key in ['architectural_type', 'artifacts_type', 'landscape_type']:
            if key in ta and isinstance(ta[key], dict) and ta[key].get('sub_type'):
                st.append(ta[key]['sub_type'])
                break
    return st

pred_sub = get_sub_types(pred_imgs)
gold_sub = get_sub_types(gold_imgs)
print(f"VL sub_type 总数: {len(set(pred_sub))}, Gold sub_type 总数: {len(set(gold_sub))}")
print(f"VL 常见 sub_type: {Counter(pred_sub).most_common(10)}")
print(f"Gold 常见 sub_type: {Counter(gold_sub).most_common(10)}")

# ===== C. visual_features 质量 =====
print("\n--- C. visual_features 质量对比 ---")

# CV: visual_elements 和 specific_feature 的多样性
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
    return {
        'count': sum(vf_counts) / len(vf_counts) if vf_counts else 0,
        'min': min(vf_counts) if vf_counts else 0,
        'max': max(vf_counts) if vf_counts else 0,
        'elements_unique': len(elements),
        'elements_top': elements.most_common(15),
        'features_unique': len(features),
        'features_top': features.most_common(15),
    }

pred_vf = analyze_vf(pred_imgs)
gold_vf = analyze_vf(gold_imgs)

print(f"VL: avg={pred_vf['count']:.1f}, min={pred_vf['min']}, max={pred_vf['max']}")
print(f"Gold: avg={gold_vf['count']:.1f}, min={gold_vf['min']}, max={gold_vf['max']}")
print(f"\nVL visual_elements 多样性: {pred_vf['elements_unique']}")
print(f"Gold visual_elements 多样性: {gold_vf['elements_unique']}")
print(f"\nVL specific_feature 多样性: {pred_vf['features_unique']}")
print(f"Gold specific_feature 多样性: {gold_vf['features_unique']}")

# ===== D. architectural_style / landscape_style 格式 =====
print("\n--- D. architectural_style / landscape_style 格式 ---")
def check_style(imgs):
    has_style = 0
    is_list = 0
    is_dict = 0
    is_str = 0
    for p in imgs:
        ta = p['target_attrs']
        for key in ['architectural_style', 'landscape_style']:
            if key in ta:
                has_style += 1
                if isinstance(ta[key], list):
                    is_list += 1
                elif isinstance(ta[key], dict):
                    is_dict += 1
                elif isinstance(ta[key], str):
                    is_str += 1
    return has_style, is_list, is_dict, is_str

vl_style = check_style(pred_imgs)
gold_style = check_style(gold_imgs)
print(f"VL: 有style={vl_style[0]}, 其中list={vl_style[1]}, dict={vl_style[2]}, str={vl_style[3]}")
print(f"Gold: 有style={gold_style[0]}, 其中list={gold_style[1]}, dict={gold_style[2]}, str={gold_style[3]}")

# ===== E. 直接质量评估: VL type_name vs gold type_name 重叠度 =====
print("\n--- E. type_name 预测准确度估算 ---")
overlap = set(pred_types.keys()) & set(gold_types.keys())
print(f"VL type_name 与 Gold 重叠: {len(overlap)}/{len(set(gold_types))}")
print(f"    重叠类别: {overlap}")
print(f"VL 独有类别: {set(pred_types.keys()) - set(gold_types.keys())}")
print(f"Gold 独有类别: {set(gold_types.keys()) - set(pred_types.keys())}")

# ===== F. 样本级质量展示 =====
print("\n--- F. 样本级对比 (随机展示) ---")
for g in gold_imgs[:3]:
    gta = g['target_attrs']
    print(f"\nGold {g['id']} ({g.get('type','')}):")
    # 找type_name
    for key in ['architectural_type', 'artifacts_type', 'landscape_type']:
        if key in gta and isinstance(gta[key], dict):
            print(f"  {key}: type_name={gta[key].get('type_name','')}, sub_type={gta[key].get('sub_type','')}")
    for key in ['architectural_style', 'landscape_style']:
        if key in gta:
            if isinstance(gta[key], list):
                print(f"  {key}: [{len(gta[key])} items] {[x.get('style_name','') for x in gta[key] if isinstance(x,dict)]}")
            elif isinstance(gta[key], dict):
                print(f"  {key}: {gta[key].get('style_name','')} / {gta[key].get('sub_style','')}")
    vf = gta.get('visual_features', [])
    if isinstance(vf, list):
        print(f"  visual_features: [{len(vf)}] {[x.get('specific_feature','') for x in vf[:5] if isinstance(x, dict)]}")

# 对比VL
for p in pred_imgs[:3]:
    pta = p['target_attrs']
    print(f"\nVL  {p['id']}:")
    for key in ['architectural_type', 'artifacts_type', 'landscape_type']:
        if key in pta and isinstance(pta[key], dict):
            print(f"  {key}: type_name={pta[key].get('type_name','')}, sub_type={pta[key].get('sub_type','')}")
    for key in ['architectural_style', 'landscape_style']:
        if key in pta:
            if isinstance(pta[key], list):
                print(f"  {key}: [{len(pta[key])} items] {[x.get('style_name','') for x in pta[key] if isinstance(x,dict)]}")
            elif isinstance(pta[key], dict):
                print(f"  {key}: {pta[key].get('style_name','')} / {pta[key].get('sub_style','')}")
    vf = pta.get('visual_features', [])
    if isinstance(vf, list):
        print(f"  visual_features: [{len(vf)}] {[x.get('specific_feature','') for x in vf[:5] if isinstance(x, dict)]}")

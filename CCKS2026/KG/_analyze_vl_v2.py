"""Analyze VL v2 quality vs old VL"""
import json
from collections import Counter, defaultdict

with open(r'E:\ccks\KG\submit_bert_vl_original.jsonl', 'r', encoding='utf-8') as f:
    old_all = [json.loads(l) for l in f if l.strip()]

with open(r'E:\ccks\KG\submit_bert_vl_v2.jsonl', 'r', encoding='utf-8') as f:
    v2_all = [json.loads(l) for l in f if l.strip()]

old_imgs = {l['id']: l for l in old_all if not l['id'].startswith('p_')}
v2_imgs = {l['id']: l for l in v2_all if not l['id'].startswith('p_')}

print('='*60)
print(' VL v2 vs Old VL - Quality Comparison')
print('='*60)

# 1. Basic stats
old_has_ta = sum(1 for l in old_imgs.values() if l.get('target_attrs'))
v2_has_ta = sum(1 for l in v2_imgs.values() if l.get('target_attrs'))

print(f'\nImages with target_attrs: {old_has_ta}/202 -> {v2_has_ta}/202')

# 2. Type name distribution
def extract_type(ta):
    for key in ['architectural_type', 'artifacts_type', 'landscape_type']:
        if key in ta and isinstance(ta[key], dict):
            return ta[key].get('type_name', ''), key.split('_')[0]
    return '', ''

old_types = Counter()
v2_types = Counter()
for l in old_imgs.values():
    tn, _ = extract_type(l.get('target_attrs', {}))
    if tn: old_types[tn] += 1
for l in v2_imgs.values():
    tn, _ = extract_type(l.get('target_attrs', {}))
    if tn: v2_types[tn] += 1

print(f'\nType name distribution:')
print(f'  {"Type":<20} {"Old VL":>10} {"VL v2":>10} {"Delta":>10}')
for tn in sorted(set(list(old_types.keys()) + list(v2_types.keys()))):
    ov = old_types.get(tn, 0)
    nv = v2_types.get(tn, 0)
    delta = nv - ov
    marker = ' ***' if delta != 0 else ''
    print(f'  {tn:<20} {ov:>10} {nv:>10} {delta:>+10}{marker}')

# 3. Visual features comparison
def extract_vf(ta, field='visual_features'):
    vf = ta.get(field, [])
    if isinstance(vf, list):
        return [item.get('specific_feature', '') for item in vf if isinstance(item, dict)]
    return []

old_vf_count = []
v2_vf_count = []
old_all_sf = []
v2_all_sf = []
for l in old_imgs.values():
    sf = extract_vf(l.get('target_attrs', {}))
    old_vf_count.append(len(sf))
    old_all_sf.extend(sf)
for l in v2_imgs.values():
    sf = extract_vf(l.get('target_attrs', {}))
    v2_vf_count.append(len(sf))
    v2_all_sf.extend(sf)

old_avg_vf = sum(old_vf_count)/len(old_vf_count) if old_vf_count else 0
v2_avg_vf = sum(v2_vf_count)/len(v2_vf_count) if v2_vf_count else 0

print(f'\nVisual features:')
print(f'  Avg visual_features per image: {old_avg_vf:.1f} -> {v2_avg_vf:.1f}')
print(f'  Unique specific_features: {len(set(old_all_sf))} -> {len(set(v2_all_sf))}')
print(f'  Total specific_features: {len(old_all_sf)} -> {len(v2_all_sf)}')

# 4. Check for blacklisted terms
blacklist = ['细腻', '精致', '典雅', '雄浑', '壮丽', '古朴', '端庄', '考究',
             '别致', '华美', '古色古香', '玲珑', '精巧', '古拙',
             '未知', '不详', '不确定', '颜色鲜艳', '造型独特', '做工精细',
             '历史悠久', '形态各异', '优美', '壮观', '迷人', '秀美']

old_black = sum(1 for sf in old_all_sf if any(b in sf for b in blacklist))
v2_black = sum(1 for sf in v2_all_sf if any(b in sf for b in blacklist))
print(f'\nBlacklist violations in specific_features: {old_black} -> {v2_black}')

# 5. Specific_feature examples
old_sf_counter = Counter(old_all_sf)
v2_sf_counter = Counter(v2_all_sf)

print(f'\nOld VL top specific_features:')
for k, v in old_sf_counter.most_common(20):
    print(f'  "{k}" x{v}')

print(f'\nVL v2 top specific_features:')
for k, v in v2_sf_counter.most_common(20):
    print(f'  "{k}" x{v}')

# 6. Format correctness
def check_format(l):
    ta = l.get('target_attrs', {})
    if not ta:
        return 'empty'
    pid = l['id']
    if pid.startswith('t1_'):
        if 'architectural_type' in ta and isinstance(ta['architectural_type'], dict):
            return 'good'
        return 'bad_arch'
    elif pid.startswith('t2_'):
        if 'artifacts_type' in ta and isinstance(ta['artifacts_type'], dict):
            return 'good'
        return 'bad_art'
    elif pid.startswith('t3_'):
        if 'landscape_type' in ta and isinstance(ta['landscape_type'], dict):
            return 'good'
        return 'bad_land'
    return 'unknown'

old_format = Counter(check_format(l) for l in old_imgs.values())
v2_format = Counter(check_format(l) for l in v2_imgs.values())
print(f'\nFormat correctness:')
print(f'  Old VL: good={old_format.get("good",0)}, bad={old_format.get("bad_arch",0)+old_format.get("bad_art",0)+old_format.get("bad_land",0)}, empty={old_format.get("empty",0)}')
print(f'  VL v2:  good={v2_format.get("good",0)}, bad={v2_format.get("bad_arch",0)+v2_format.get("bad_art",0)+v2_format.get("bad_land",0)}, empty={v2_format.get("empty",0)}')

# 7. Landscape style format
old_land_style_ok = 0
v2_land_style_ok = 0
for l in old_imgs.values():
    ta = l.get('target_attrs', {})
    if 'landscape_style' in ta:
        if isinstance(ta['landscape_style'], list):
            old_land_style_ok += 1
for l in v2_imgs.values():
    ta = l.get('target_attrs', {})
    if 'landscape_style' in ta:
        if isinstance(ta['landscape_style'], list):
            v2_land_style_ok += 1
print(f'\nLandscape style (list format):')
old_lands = sum(1 for l in old_imgs.values() if l['id'].startswith('t3_'))
v2_lands = sum(1 for l in v2_imgs.values() if l['id'].startswith('t3_'))
print(f'  Old VL: {old_land_style_ok}/{old_lands} landscape images correct')
print(f'  VL v2:  {v2_land_style_ok}/{v2_lands} landscape images correct')

# 8. Subtype filled rate
def has_subtype(ta):
    for key in ['architectural_type', 'artifacts_type', 'landscape_type']:
        if key in ta and isinstance(ta[key], dict):
            sub = ta[key].get('sub_type', '')
            if sub and sub.strip():
                return True
    return False

old_sub = sum(1 for l in old_imgs.values() if has_subtype(l.get('target_attrs', {})))
v2_sub = sum(1 for l in v2_imgs.values() if has_subtype(l.get('target_attrs', {})))
print(f'\nSub_type filled: {old_sub}/202 -> {v2_sub}/202')

# 9. Duplicate specific_features
old_dup = sum(1 for l in old_imgs.values() for sf in [extract_vf(l.get('target_attrs', {}))] if len(sf) != len(set(sf)))
v2_dup = sum(1 for l in v2_imgs.values() for sf in [extract_vf(l.get('target_attrs', {}))] if len(sf) != len(set(sf)))
print(f'\nImages with duplicate specific_features: {old_dup} -> {v2_dup}')

# 10. Empty subtype check for each category
print(f'\n\nDetailed per-category analysis:')
for prefix, cat_name in [('t1_', '建筑'), ('t2_', '文物'), ('t3_', '景观')]:
    old_cat = [l for i, l in old_imgs.items() if i.startswith(prefix)]
    v2_cat = [l for i, l in v2_imgs.items() if i.startswith(prefix)]
    
    old_tn = Counter()
    v2_tn = Counter()
    for l in old_cat:
        tn, _ = extract_type(l.get('target_attrs', {}))
        if tn: old_tn[tn] += 1
    for l in v2_cat:
        tn, _ = extract_type(l.get('target_attrs', {}))
        if tn: v2_tn[tn] += 1
    
    print(f'\n  [{cat_name}] {len(old_cat)} images:')
    for tn in sorted(set(list(old_tn.keys()) + list(v2_tn.keys()))):
        print(f'    {tn:<20} {old_tn.get(tn,0):>4} -> {v2_tn.get(tn,0):>4}')

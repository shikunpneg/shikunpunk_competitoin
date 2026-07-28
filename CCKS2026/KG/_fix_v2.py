"""
Fix VL v2 format issues + generate submit_v2.jsonl
Also cleans passage entities (noise filter)
"""
import json, re
from collections import Counter

# ========== Gold reference ==========
GOLD_TYPENAMES = {
    '民居建筑', '园囿建筑', '宫殿衙署', '宗教建筑', '祭祀坛庙', '近现代建筑', '陵墓建筑', '商业会馆', '教育书院',
    '陶瓷器', '文房用具', '书画', '雕塑造像', '甲骨石刻砖瓦', '金属器', '漆器', '家具', '玉石器', '织绣',
    '古籍碑帖', '珠宝首饰', '玺印符牌', '青铜器', '金银器', '珐琅器', '乐器法器',
    '地质奇观', '水域风光', '名胜景区', '生态景观', '名山胜岳', '天象季相景观',
}

# Known sub_type values from gold standard
VALID_SUBTYPES = {
    '四合院', '土楼', '围屋', '窑洞', '天井院', '一颗印',
    '私家园林', '皇家园林', '寺观园林',
    '皇家宫殿', '官署', '府邸',
    '佛寺', '佛塔', '道观', '经堂', '清真寺',
    '坛庙', '祠堂', '宗祠',
    '纪念性建筑', '革命旧址', '使馆建筑',
    '陵墓', '墓葬',
    '会馆', '商铺',
    '书院', '学堂',
    '喀斯特溶洞', '丹霞地貌', '石林', '雅丹地貌', '冰川', '火山', '峡谷',
    '观光游憩河段', '湖泊景区', '瀑布群', '泉', '海滩', '溪流',
    '风景名胜区', '森林公园', '自然保护区',
    '梯田', '草原', '森林', '湿地', '茶园', '竹林',
    '名山', '高山', '奇峰',
    '云海', '日出', '晚霞', '雾凇', '雪景',
    '印泥盒', '笔筒', '砚台', '笔洗', '镇纸', '墨床',
    '绘画', '书法', '册页', '手卷', '扇面',
    '佛造像', '铜像', '石雕', '木雕', '泥塑',
    '画像石', '碑刻', '瓦当', '墓志',
    '铜镜', '铜壶', '铜灯', '铜洗',
    '漆盒', '漆盘', '漆屏风', '漆奁',
    '圈椅', '架子床', '屏风', '案桌', '箱柜',
    '玉璧', '玉琮', '玉佩', '玉环',
    '刺绣', '缂丝', '织锦',
    '拓片', '古籍', '法帖',
    '项链', '头饰', '手镯', '戒指',
    '官印', '私印', '符节',
    '青铜鼎', '青铜尊', '青铜爵',
    '金碗', '银壶', '金簪',
    '景泰蓝', '画珐琅',
    '编钟', '铜鼓', '法螺',
}

TYPE_KEYS = ['architectural_type', 'artifacts_type', 'landscape_type']


def fix_vl_format(ta):
    """Fix VL v2 flat string format issues"""
    if not ta or not isinstance(ta, dict):
        return {}

    # 1. Convert flat string type fields to nested dicts
    for key in TYPE_KEYS:
        if key in ta:
            if isinstance(ta[key], str):
                # Flat format: "artifacts_type": "金属器"
                ta[key] = {"type_name": ta[key], "sub_type": ""}
            elif isinstance(ta[key], dict):
                # Clean type_name
                tn = ta[key].get('type_name', '')
                if '从以下选' in tn or '如:' in tn or len(tn) > 20:
                    ta[key]['type_name'] = ''

                # Fix: if type_name is actually a sub_type
                if tn and tn not in GOLD_TYPENAMES and tn in VALID_SUBTYPES:
                    ta[key]['sub_type'] = tn
                    ta[key]['type_name'] = ''

    # 2. Clean visual_features
    vf = ta.get('visual_features', [])
    if isinstance(vf, list):
        cleaned = []
        seen = set()
        for item in vf:
            if not isinstance(item, dict):
                continue
            sf = item.get('specific_feature', '')
            if not sf or sf.strip() == '':
                continue
            if sf in seen:
                continue
            seen.add(sf)
            cleaned.append(item)
        ta['visual_features'] = cleaned

    # 3. Ensure landscape_style is list of dict
    if 'landscape_style' in ta:
        ls = ta['landscape_style']
        if isinstance(ls, str):
            ta['landscape_style'] = [{'style_name': ls, 'sub_style': ''}]
        elif isinstance(ls, dict):
            ta['landscape_style'] = [ls]
        elif isinstance(ls, list):
            ta['landscape_style'] = [
                item if isinstance(item, dict) else {'style_name': str(item), 'sub_style': ''}
                for item in ls
            ]

    # 4. Ensure architectural_style is dict
    if 'architectural_style' in ta:
        as_ = ta['architectural_style']
        if isinstance(as_, str):
            ta['architectural_style'] = {'style_name': as_, 'sub_style': ''}
        elif isinstance(as_, list) and len(as_) > 0:
            ta['architectural_style'] = as_[0] if isinstance(as_[0], dict) else {'style_name': str(as_[0]), 'sub_style': ''}

    return ta


def clean_passage_entity(name):
    """Filter noise entities"""
    if not isinstance(name, str):
        return False
    # Remove single chars
    if len(name) <= 1:
        return False
    # Remove JSON syntax noise
    if re.search(r'[{}[\]\\,:]', name):
        return False
    # Remove very long entities (likely noise)
    if len(name) > 80:
        return False
    return True


def clean_passage_relation(r):
    """Clean relations"""
    if not isinstance(r, dict):
        return None
    if not all(k in r for k in ['subject', 'description', 'object']):
        return None
    # Shorten very long descriptions
    if len(r.get('description', '')) > 15:
        # Truncate to first 12 chars
        r['description'] = r['description'][:12]
    return r


# ===== Fix VL v2 =====
print("Step 1: Fixing VL v2 format...")
with open(r'E:\ccks\KG\submit_bert_vl_v2.jsonl', 'r', encoding='utf-8') as f:
    v2_lines = [json.loads(l) for l in f if l.strip()]

v2_images = {}
before_flat = 0
after_flat = 0
for l in v2_lines:
    if l['id'].startswith('p_'):
        continue
    ta = l.get('target_attrs', {})

    # Count flat format before fix
    has_flat = any(k in ta and isinstance(ta[k], str) for k in TYPE_KEYS)
    if has_flat:
        before_flat += 1

    # Fix
    ta = fix_vl_format(ta)

    # Verify after fix
    has_nested = any(k in ta and isinstance(ta[k], dict) and ta[k].get('type_name', '') for k in TYPE_KEYS)
    if has_nested:
        after_flat += 1

    v2_images[l['id']] = {"id": l['id'], "entities": [], "relations": [], "target_attrs": ta}

print(f"  Flat format images: {before_flat} -> {after_flat} fixed")

# Stats after fix
type_names = Counter()
for img_id, l in v2_images.items():
    ta = l['target_attrs']
    for key in TYPE_KEYS:
        if key in ta and isinstance(ta[key], dict):
            tn = ta[key].get('type_name', '')
            if tn:
                type_names[tn] += 1
print(f"  Type names found: {len(type_names)} unique")
for tn, cnt in type_names.most_common():
    print(f"    {tn}: {cnt}")

# ===== Fix passage entities =====
print("\nStep 2: Cleaning passage entities...")
with open(r'E:\ccks\KG\submit_passage_llm.jsonl', 'r', encoding='utf-8') as f:
    passage_lines = [json.loads(l) for l in f if l.strip()]

passage_map = {}
total_ents_before = 0
total_ents_after = 0
total_rels_before = 0
total_rels_after = 0
noise_removed = 0

for l in passage_lines:
    if not l['id'].startswith('p_'):
        continue
    # Clean entities
    old_ents = l.get('entities', [])
    total_ents_before += len(old_ents)
    new_ents = [e for e in old_ents if clean_passage_entity(e)]
    noise_removed += len(old_ents) - len(new_ents)
    total_ents_after += len(new_ents)
    l['entities'] = new_ents

    # Clean relations
    old_rels = l.get('relations', [])
    total_rels_before += len(old_rels)
    new_rels = [clean_passage_relation(r) for r in old_rels]
    new_rels = [r for r in new_rels if r is not None]
    total_rels_after += len(new_rels)
    l['relations'] = new_rels

    passage_map[l['id']] = l

print(f"  Entities: {total_ents_before} -> {total_ents_after} (removed {noise_removed} noise)")
print(f"  Relations: {total_rels_before} -> {total_rels_after}")

# ===== Generate submit_v2 =====
print("\nStep 3: Generating submit_v2.jsonl...")
with open(r'E:\ccks\KG\dataset-b\dataset\test_b.jsonl', 'r', encoding='utf-8') as f:
    test_b = [json.loads(l) for l in f if l.strip()]

v2_results = []
for s in test_b:
    pid = s['id']
    if pid.startswith('p_') and pid in passage_map:
        p = passage_map[pid]
        v2_results.append({
            "id": pid,
            "entities": p.get('entities', []),
            "relations": p.get('relations', []),
            "target_attrs": {}
        })
    elif pid in v2_images:
        v2_results.append(v2_images[pid])
    else:
        print(f"  WARNING: {pid} not found!")
        v2_results.append({"id": pid, "entities": [], "relations": [], "target_attrs": {}})

v2_path = r'E:\ccks\KG\submit_v2.jsonl'
with open(v2_path, 'w', encoding='utf-8') as f:
    for r in v2_results:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

# Stats
passages_out = [r for r in v2_results if r['id'].startswith('p_')]
images_out = [r for r in v2_results if not r['id'].startswith('p_')]
img_with_ta = sum(1 for r in images_out if r.get('target_attrs'))
img_ok_format = 0
for r in images_out:
    ta = r.get('target_attrs', {})
    pid_prefix = r['id'].split('_')[0]
    if pid_prefix == 't1' and 'architectural_type' in ta and isinstance(ta.get('architectural_type'), dict) and ta['architectural_type'].get('type_name', ''):
        img_ok_format += 1
    elif pid_prefix == 't2' and 'artifacts_type' in ta and isinstance(ta.get('artifacts_type'), dict) and ta['artifacts_type'].get('type_name', ''):
        img_ok_format += 1
    elif pid_prefix == 't3' and 'landscape_type' in ta and isinstance(ta.get('landscape_type'), dict) and ta['landscape_type'].get('type_name', ''):
        img_ok_format += 1

print(f"\nsubmit_v2.jsonl: {len(v2_results)} entries")
print(f"  Passages: {len(passages_out)} ({sum(len(r.get('entities',[])) for r in passages_out)} ents, {sum(len(r.get('relations',[])) for r in passages_out)} rels)")
print(f"  Images: {len(images_out)} (with TA: {img_with_ta}, valid format: {img_ok_format})")
print(f"\nDone!")

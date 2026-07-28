"""根据cache_v04生成v0.4最终CSV"""
import json, os, csv

CACHE_DIR = 'cache_v04'
V0_2_CSV = 'dataset/submit_v0.2.csv'
TEST_PATH = 'dataset/test_a.jsonl'
TRAIN_PATH = 'dataset/train.jsonl'
OUTPUT_CSV = 'dataset/submit_v0.4.csv'
OUTPUT_JSONL = 'dataset/submit_v0.4.jsonl'

# 读v0.2子任务一
v2_results = {}
with open(V0_2_CSV, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for r in reader:
        v2_results[r['id']] = r

# 模板fallback
from collections import Counter, defaultdict
type_stats = defaultdict(lambda: defaultdict(Counter))
with open(TRAIN_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line: continue
        s = json.loads(line)
        if 'passage' in s: continue
        t = s['type']
        ta = s['target_attrs']
        for k, v in ta.items():
            if isinstance(v, dict):
                tn = v.get('type_name','') or v.get('style_name','')
                st = v.get('sub_type','') or v.get('sub_style','')
                if isinstance(tn, str) and tn: type_stats[t][k+'_name'].update([tn])
                if isinstance(st, str) and st: type_stats[t][k+'_sub'].update([st])
            elif isinstance(v, list):
                for it in v:
                    if isinstance(it, dict):
                        ve = it.get('visual_elements','') or it.get('style_name','')
                        sf = it.get('specific_feature','') or it.get('sub_style','')
                        if isinstance(ve, str) and ve: type_stats[t][k+'_elem'].update([ve])
                        if isinstance(sf, str) and sf: type_stats[t][k+'_feat'].update([sf])

def template_fallback(entity_type):
    stats = type_stats.get(entity_type, {})
    if entity_type == "architectural_spot":
        tn = stats.get("architectural_type_name", Counter()).most_common(1)
        st = stats.get("architectural_type_sub", Counter()).most_common(1)
        sn = stats.get("architectural_style_name", Counter()).most_common(1)
        ss = stats.get("architectural_style_sub", Counter()).most_common(1)
        elems = stats.get("visual_features_elem", Counter()).most_common(5)
        feats = stats.get("visual_features_feat", Counter()).most_common(5)
        n = max(len(elems), len(feats), 5)
        return {
            "architectural_type": {"type_name": tn[0][0] if tn else "", "sub_type": st[0][0] if st else ""},
            "architectural_style": {"style_name": sn[0][0] if sn else "", "sub_style": ss[0][0] if ss else ""},
            "visual_features": [{"visual_elements": elems[i][0] if i < len(elems) else "", "specific_feature": feats[i][0] if i < len(feats) else ""} for i in range(n)]
        }
    elif entity_type == "artifacts":
        tn = stats.get("artifacts_type_name", Counter()).most_common(1)
        st = stats.get("artifacts_type_sub", Counter()).most_common(1)
        elems = stats.get("visual_features_elem", Counter()).most_common(5)
        feats = stats.get("visual_features_feat", Counter()).most_common(5)
        n = max(len(elems), len(feats), 5)
        return {
            "artifacts_type": {"type_name": tn[0][0] if tn else "", "sub_type": st[0][0] if st else ""},
            "visual_features": [{"visual_elements": elems[i][0] if i < len(elems) else "", "specific_feature": feats[i][0] if i < len(feats) else ""} for i in range(n)]
        }
    elif entity_type == "landscape":
        tn = stats.get("landscape_type_name", Counter()).most_common(1)
        st = stats.get("landscape_type_sub", Counter()).most_common(1)
        sn = stats.get("landscape_style_elem", Counter()).most_common(3)
        ss = stats.get("landscape_style_feat", Counter()).most_common(3)
        elems = stats.get("visual_features_elem", Counter()).most_common(5)
        feats = stats.get("visual_features_feat", Counter()).most_common(5)
        n_style = max(len(sn), len(ss), 3)
        n_vf = max(len(elems), len(feats), 5)
        return {
            "landscape_type": {"type_name": tn[0][0] if tn else "", "sub_type": st[0][0] if st else ""},
            "landscape_style": [{"style_name": sn[i][0] if i < len(sn) else "", "sub_style": ss[i][0] if i < len(ss) else ""} for i in range(n_style)],
            "visual_features": [{"visual_elements": elems[i][0] if i < len(elems) else "", "specific_feature": feats[i][0] if i < len(feats) else ""} for i in range(n_vf)]
        }
    return {}


# 合并
all_results = []
with open(TEST_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line: continue
        s = json.loads(line)
        pid = s['id']
        if 'passage' in s:
            # 子任务一：用v0.2结果
            if pid in v2_results:
                r = v2_results[pid]
                all_results.append({
                    'id': pid,
                    'entities': json.loads(r['entities']),
                    'relations': json.loads(r['relations']),
                    'target_attrs': {}
                })
            else:
                all_results.append({'id': pid, 'entities': [], 'relations': [], 'target_attrs': {}})
        else:
            # 子任务二：用cache_v04
            cache_file = os.path.join(CACHE_DIR, f'{pid}.json')
            attrs = {}
            if os.path.exists(cache_file):
                with open(cache_file, 'r', encoding='utf-8') as f:
                    attrs = json.load(f)
            if not attrs:
                attrs = template_fallback(s.get('type', ''))
            all_results.append({'id': pid, 'entities': [], 'relations': [], 'target_attrs': attrs})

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

with open(OUTPUT_JSONL, 'w', encoding='utf-8') as f:
    for r in all_results:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

print('Done!', OUTPUT_CSV)
nonempty = sum(1 for r in all_results if r['target_attrs'])
print('子任务二有内容:', nonempty, '/200')

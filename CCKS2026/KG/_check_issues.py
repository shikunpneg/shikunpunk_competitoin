"""Check all potential issues"""
import json, os

print("=" * 50)
print("1. SUBMIT V1 FORMAT CHECK")
print("=" * 50)

# Check submit_v1 format
with open(r'E:\ccks\KG\submit_v1.jsonl', 'r', encoding='utf-8') as f:
    v1 = [json.loads(l) for l in f if l.strip()]

print(f"Total entries: {len(v1)}")

# Check passage entries
passages = [l for l in v1 if l['id'].startswith('p_')]
images = [l for l in v1 if not l['id'].startswith('p_')]

print(f"Passages: {len(passages)}, Images: {len(images)}")

# Check format of first 5 passages
for p in passages[:3]:
    ent_types = set(type(e).__name__ for e in p.get('entities', []))
    rel_fields = set()
    for r in p.get('relations', []):
        rel_fields.update(r.keys())
    has_ta = bool(p.get('target_attrs'))
    print(f"  {p['id']}: ents={len(p.get('entities',[]))} ({ent_types}), rels={len(p.get('relations',[]))} fields={rel_fields}, ta={has_ta}")

# Check image format
for img in images[:3]:
    ta = img.get('target_attrs', {})
    ta_type = type(ta).__name__
    print(f"  {img['id']}: target_attrs is {ta_type}, keys={list(ta.keys())[:5]}")

# Check that all test_b IDs are covered
with open(r'E:\ccks\KG\dataset-b\dataset\test_b.jsonl', 'r', encoding='utf-8') as f:
    test_b = [json.loads(l) for l in f if l.strip()]
test_ids = {l['id'] for l in test_b}
v1_ids = {l['id'] for l in v1}
missing = test_ids - v1_ids
extra = v1_ids - test_ids
print(f"\nID coverage: missing={len(missing)}, extra={len(extra)}")
if missing: print(f"  Missing: {list(missing)[:5]}")
if extra: print(f"  Extra: {list(extra)[:5]}")

print("\n" + "=" * 50)
print("2. PASSAGE ENTITY QUALITY CONCERNS")
print("=" * 50)

with open(r'E:\ccks\KG\submit_passage_llm.jsonl', 'r', encoding='utf-8') as f:
    p_lines = [json.loads(l) for l in f if l.strip()]
p_passages = [l for l in p_lines if l['id'].startswith('p_')]

# Check single-char entities
all_ents = [e for p in p_passages for e in p.get('entities', []) if isinstance(e, str)]
single_char = [e for e in all_ents if len(e) == 1]
print(f"Single-char entities: {len(single_char)}")
if single_char:
    from collections import Counter
    for k, v in Counter(single_char).most_common(15):
        print(f"  '{k}' x{v}")

# Entities containing JSON syntax
json_ents = [e for e in all_ents if any(c in e for c in '{[}],:')]
print(f"\nEntities with JSON syntax chars: {len(json_ents)}")
if json_ents:
    for e in json_ents[:10]:
        print(f"  '{e[:50]}'")

# Entity length outliers
len_50 = [e for e in all_ents if len(e) > 50]
print(f"\nEntities longer than 50 chars: {len(len_50)}")
if len_50:
    for e in len_50[:5]:
        print(f"  '{e[:80]}...'")

# Check entity type field (should be strings, not dicts)
print(f"\nAll entities are strings: {all(isinstance(e, str) for e in all_ents)}")

# Check relation format
all_rels = [r for p in p_passages for r in p.get('relations', []) if isinstance(r, dict)]
bad_rels = [r for r in all_rels if not all(k in r for k in ['subject', 'description', 'object'])]
print(f"\nRelations missing required fields (subject/description/object): {len(bad_rels)}")

# Custom descriptions too long
long_rels = [r for r in all_rels if len(r.get('description', '')) > 15]
print(f"Relations with long descriptions (>15 chars): {len(long_rels)}")
if long_rels:
    for r in long_rels[:5]:
        print(f"  '{r['subject']}' - '{r['description']}' - '{r['object']}'")

print("\n" + "=" * 50)
print("3. VL V2 EXTRA CHECK")
print("=" * 50)

with open(r'E:\ccks\KG\submit_bert_vl_v2.jsonl', 'r', encoding='utf-8') as f:
    v2 = [json.loads(l) for l in f if l.strip()]
v2_imgs = [l for l in v2 if not l['id'].startswith('p_')]
print(f"VL v2 total images: {len(v2_imgs)}")

# Count flat-format issues
flat = 0
for l in v2_imgs:
    ta = l.get('target_attrs', {})
    for key in ['architectural_type', 'artifacts_type', 'landscape_type']:
        if key in ta and isinstance(ta[key], str):
            flat += 1
            break
print(f"Images with flat string type format: {flat}")

# Count type_name presence in nested dict
nested_with_tn = 0
for l in v2_imgs:
    ta = l.get('target_attrs', {})
    for key in ['architectural_type', 'artifacts_type', 'landscape_type']:
        if key in ta and isinstance(ta[key], dict) and ta[key].get('type_name'):
            nested_with_tn += 1
            break
print(f"Images with correct nested format + type_name: {nested_with_tn}")

# visual_features stats
vf_counts = []
for l in v2_imgs:
    ta = l.get('target_attrs', {})
    vf = ta.get('visual_features', [])
    if isinstance(vf, list):
        vf_counts.append(len(vf))
if vf_counts:
    print(f"Visual features: avg={sum(vf_counts)/len(vf_counts):.1f}, min={min(vf_counts)}, max={max(vf_counts)}")

print("\n" + "=" * 50)
print("4. OLD VL vs PROMPT ISSUES")
print("=" * 50)

with open(r'E:\ccks\KG\submit_bert_vl_original.jsonl', 'r', encoding='utf-8') as f:
    old = [json.loads(l) for l in f if l.strip()]
old_imgs = [l for l in old if not l['id'].startswith('p_')]

from collections import Counter
old_type_names = Counter()
for l in old_imgs:
    ta = l.get('target_attrs', {})
    for key in ['architectural_type', 'artifacts_type', 'landscape_type']:
        if key in ta and isinstance(ta[key], dict):
            tn = ta[key].get('type_name', '')
            if tn:
                old_type_names[tn] += 1
                
print("Old VL type_name distribution:")
for tn, cnt in old_type_names.most_common():
    print(f"  {tn}: {cnt}")

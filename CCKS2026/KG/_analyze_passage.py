"""Analyze passage LLM extraction quality - correct format"""
import json
from collections import Counter

with open(r'E:\ccks\KG\submit_passage_llm.jsonl', 'r', encoding='utf-8') as f:
    lines = [json.loads(l) for l in f if l.strip()]

passages = [l for l in lines if l['id'].startswith('p_')]
print('=== Passage LLM Quality Analysis ===')
print(f'Total passages: {len(passages)}')
print('')

ents = [e for p in passages for e in p.get('entities', []) if isinstance(e, str)]
rels = [r for p in passages for r in p.get('relations', []) if isinstance(r, dict)]

print(f'Entities: {len(ents)} (avg {len(ents)/len(passages):.1f}/passage)')
print(f'Relations: {len(rels)} (avg {len(rels)/len(passages):.1f}/passage)')
print('')

# Entity stats
name_dist = Counter(ents)
print(f'Unique entity names: {len(name_dist)}')
print(f'Most common entities:')
for k, v in name_dist.most_common(15):
    print(f'  "{k}" x{v}')

# Entities shorter than 2 chars (probably noise)
short_ents = [e for e in ents if len(e) < 2]
print(f'\nEntities with len<2 (noise): {len(short_ents)}')
if short_ents:
    print(f'  Examples: {Counter(short_ents).most_common(10)}')

# Relation stats
rel_types = Counter(r.get('description', '') for r in rels)
print(f'\nRelation descriptions ({len(rel_types)} unique):')
for k, v in rel_types.most_common(30):
    print(f'  "{k}": {v}')

# Relation subject/object stats
subj_dist = Counter(r.get('subject', '') for r in rels)
obj_dist = Counter(r.get('object', '') for r in rels)
print(f'\nUnique subjects: {len(subj_dist)}')
print(f'Unique objects: {len(obj_dist)}')

# Entity count per passage
ent_counts = [len(p.get('entities', [])) for p in passages]
print(f'\nEntities per passage: min={min(ent_counts)}, max={max(ent_counts)}, median={sorted(ent_counts)[len(ent_counts)//2]}')
print(f'  distribution:')
for bucket in [(0,0),(1,5),(6,10),(11,20),(21,30),(31,50),(51,100),(101,999)]:
    cnt = sum(1 for c in ent_counts if bucket[0] <= c <= bucket[1])
    print(f'    {bucket[0]:>3d}-{bucket[1]:>3d}: {cnt} passages')

# Relation count per passage
rel_counts = [len(p.get('relations', [])) for p in passages]
print(f'\nRelations per passage: min={min(rel_counts)}, max={max(rel_counts)}, median={sorted(rel_counts)[len(rel_counts)//2]}')
print(f'  distribution:')
for bucket in [(0,0),(1,5),(6,10),(11,20),(21,30),(31,50),(51,100),(101,999)]:
    cnt = sum(1 for c in rel_counts if bucket[0] <= c <= bucket[1])
    print(f'    {bucket[0]:>3d}-{bucket[1]:>3d}: {cnt} passages')

# Empty passages
empty_ents = [p['id'] for p in passages if not p.get('entities')]
empty_rels = [p['id'] for p in passages if not p.get('relations')]
print(f'\nPassages with 0 entities: {len(empty_ents)}')
print(f'Passages with 0 relations: {len(empty_rels)}')

# Relation subject/object overlap with entities
all_ent_set = set(ents)
rel_subjs = set(r.get('subject', '') for r in rels)
rel_objs = set(r.get('object', '') for r in rels)
missing_ents = (rel_subjs | rel_objs) - all_ent_set
print(f'\nEntities in relations but not in entity list: {len(missing_ents)}')
if missing_ents:
    print(f'  Examples: {list(missing_ents)[:10]}')

# Key observations
print('\n=== Key Observations ===')
# Long tail of rare entities
rare = sum(1 for v in name_dist.values() if v == 1)
print(f'Entities appearing only once: {rare} ({rare/len(name_dist)*100:.1f}% of unique)')

# Average relation description length
desc_lens = [len(r.get('description', '')) for r in rels]
avg_desc = sum(desc_lens)/len(desc_lens) if desc_lens else 0
print(f'Avg description length: {avg_desc:.1f} chars')

# Check for very long descriptions (likely noise)
long_desc = [r for r in rels if len(r.get('description','')) > 15]
print(f'Relations with desc>15 chars: {len(long_desc)}')
if long_desc:
    print(f'  Examples:')
    for r in long_desc[:10]:
        print(f'    "{r["subject"]}" - "{r["description"]}" - "{r["object"]}"')

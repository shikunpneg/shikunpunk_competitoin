"""Debug test for E_lgb_filter: single sample, correct pipeline."""
import sys, json, re, os
sys.path.insert(0, '/root/autodl-tmp/ccks')
from vllm_utils import vllm_text
from lgb_filter import LGBFilter

# Import jieba_quick from run_v_a4_relations
sys.argv = ['run_v_a4_relations']  # prevent argparse from running main()
import run_v_a4_relations as R

DATA_DIR = '/root/autodl-tmp/ccks/dataset'
with open(f'{DATA_DIR}/train.jsonl', encoding='utf-8') as f:
    entries = [json.loads(l) for l in f if json.loads(l).get('passage')]

sample = entries[-1]
text = sample['passage'][:1500]
gold_relations = {(r['subject'], r['object']) for r in sample['relations']}

entity_dict = {}
for e in entries:
    for ent in e['entities']:
        entity_dict[ent] = 1

print(f'Sample: {sample["id"]}')
print(f'Text length: {len(sample["passage"])}')
print(f'Gold entities: {len(sample["entities"])}')
print(f'Gold relations: {len(gold_relations)}')
print(f'Entity dict size: {len(entity_dict)}')

# === CORRECT PIPELINE: jieba_quick first ===
pred_ents = R.jieba_quick(text, entity_dict)
print(f'\njieba_quick entities: {len(pred_ents)}')
print(f'Entities: {pred_ents[:15]}...')

lgb_flt = LGBFilter('/root/autodl-tmp/ccks/lgb_filter.pkl')

if len(pred_ents) >= 2:
    pairs = lgb_flt.filter_pairs(pred_ents, text, threshold=0.6)
    print(f'LGB filtered pairs: {len(pairs)}')
    pairs = pairs[:20]
    print(f'Top-20 pairs:')
    for e1, e2, p in pairs:
        print(f'  {e1} -> {e2}: {p:.4f}')

    # Build pair strings for prompt
    pair_strs = [f'{i+1}. "{e1}" -> "{e2}"' for i, (e1, e2, p) in enumerate(pairs)]
    pairs_str = '\n'.join(pair_strs)

    PROMPT_FILTERED = """You are a knowledge graph expert. Given a text and candidate entity pairs, determine which pairs have a real relation and describe it.

## Task
For each candidate pair below, read the text. If the text describes a relation between them, output one triple. Skip pairs with no evidence in the text.

**IMPORTANT**: If NONE of the candidate pairs have a relation in the text, output EXACTLY:
{{"relations": []}}

## Output format - strict JSON, exactly:
{{"relations": [{{"subject": "Lu Buwei", "description": "helped", "object": "Zichu"}}]}}

## Candidate pairs to evaluate
{candidate_pairs}

## Text
{text}

## Output JSON only (no explanation):"""

    prompt = PROMPT_FILTERED.format(candidate_pairs=pairs_str, text=text)
    print(f'\nPrompt length: {len(prompt)} chars')

    resp = vllm_text(prompt, max_tokens=3000)
    print(f'\nLLM response ({len(resp)} chars):')
    print(resp[:800])

    pred_rels = R.parse_relations(resp, list(entity_dict.keys()))
    print(f'\nParsed relations: {len(pred_rels)}')
    for r in pred_rels[:10]:
        s = r.get('subject', '?')
        o = r.get('object', '?')
        d = r.get('description', '?')
        match = 'Y' if (s, o) in gold_relations else 'N'
        print(f'  {match} ({s}, {d}, {o})')

    matched = sum(1 for r in pred_rels if (r.get('subject',''), r.get('object','')) in gold_relations)
    print(f'\nMatched gold: {matched}/{len(gold_relations)}')
else:
    print('Not enough entities for LGB filtering')

print('DEBUG TEST COMPLETE')

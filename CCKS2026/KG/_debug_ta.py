"""检查 target_attrs 格式"""
import json

with open('submit_bert_vl.jsonl', 'r', encoding='utf-8') as f:
    lines = [json.loads(l) for l in f]

for l in lines:
    if not l['id'].startswith('p_'):
        ta = l['target_attrs']
        print(f'=== {l["id"]} ===')
        print(json.dumps(ta, ensure_ascii=False, indent=2))
        print(f'\ntype_name in top level: {"type_name" in ta}')
        print(f'top keys: {list(ta.keys())}')
        break

"""快速测试LLM抽取"""
import json, time, sys
sys.path.insert(0, 'e:/ccks/KG')
from run_baseline import extract_entities_relations_llm

samples = []
with open('dataset/test_a.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line: continue
        s = json.loads(line)
        if 'passage' in s:
            samples.append(s)
        if len(samples) >= 2: break

for s in samples:
    pid = s['id']
    passage = s['passage']
    print('=== ' + pid + ' ===')
    print('Length:', len(passage))
    t0 = time.time()
    result = extract_entities_relations_llm(passage, cache_key='test_' + pid)
    print('Time:', round(time.time()-t0, 1), 's')
    print('Entities:', result['entities'])
    print('Relations:', result['relations'])
    print()

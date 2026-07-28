"""检查v2.0任务一结果"""
import json, os
from collections import Counter

cache = 'cache_b_v20'
counts = []
samples = []
for f in os.listdir(cache):
    if f.startswith('p_') and f.endswith('.json'):
        with open(f'{cache}/{f}', encoding='utf-8') as fp:
            d = json.load(fp)
        n = len(d.get('entities', []))
        counts.append(n)
        if len(samples) < 3:
            samples.append((f, d))

print(f'Total: {len(counts)}')
print(f'Avg entities: {sum(counts)/len(counts):.1f}')
print(f'Min: {min(counts)}, Max: {max(counts)}')
print(f'Distribution top10: {sorted(Counter(counts).items())[:10]}')
print()
for f, d in samples:
    name = f
    ents = d['entities']
    print(f'=== {name} (e={len(ents)}) ===')
    print(f'  First 15:', ents[:15])
    print()

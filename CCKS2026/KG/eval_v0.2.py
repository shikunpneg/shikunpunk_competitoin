"""评估v0.2的子任务一在训练集上的实际效果"""
import json
import os
import sys
sys.path.insert(0, 'e:/ccks/KG')

# 直接读取cache的结果
cache_dir = 'cache'
train_path = 'dataset/train.jsonl'

# 训练集子任务一前10条
samples = []
with open(train_path, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line: continue
        s = json.loads(line)
        if 'passage' in s:
            samples.append(s)
        if len(samples) >= 10: break

import random
random.seed(42)
samples = random.sample(samples, min(5, len(samples)))

# 调用LLM抽取
from run_baseline import extract_entities_relations_llm, parse_llm_response

total_p = total_r = total_f1 = 0
for sample in samples:
    pid = sample['id']
    passage = sample['passage']
    gold_e = set(sample['entities'])
    cache_key = f'eval_v2_{pid}'

    result = extract_entities_relations_llm(passage, cache_key=cache_key)
    pred_e = set(result['entities'])

    tp = len(gold_e & pred_e)
    fp = len(pred_e - gold_e)
    fn = len(gold_e - pred_e)
    p = tp / (tp + fp) if (tp + fp) > 0 else 0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
    total_p += p
    total_r += r
    total_f1 += f1

    print(f'\n{pid}:')
    print(f'  Gold={len(gold_e)}, Pred={len(pred_e)}, TP={tp}')
    print(f'  P={p:.3f}, R={r:.3f}, F1={f1:.3f}')
    missed = list(gold_e - pred_e)[:5]
    if missed:
        print(f'  Missed: {missed}')

n = len(samples)
print(f'\n=== Average: P={total_p/n:.3f}, R={total_r/n:.3f}, F1={total_f1/n:.3f} ===')

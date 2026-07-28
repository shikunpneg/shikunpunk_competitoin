"""Check if we can estimate passage LLM score on training data"""
import json

with open(r'E:\ccks\KG\dataset-b\dataset\train.jsonl', 'r', encoding='utf-8') as f:
    train = [json.loads(l) for l in f if l.strip()]

with open(r'E:\ccks\KG\dataset-b\dataset\test_b.jsonl', 'r', encoding='utf-8') as f:
    test = [json.loads(l) for l in f if l.strip()]

train_ids = {l['id'] for l in train}
test_ids = {l['id'] for l in test}

train_p = [l['id'] for l in train if l['id'].startswith('p_')]
test_p = [l['id'] for l in test if l['id'].startswith('p_')]

print('Train passage IDs:', sorted(train_p)[:5], '...', sorted(train_p)[-5:])
print('Test passage IDs:', sorted(test_p)[:5], '...', sorted(test_p)[-5:])
print('Overlap between train and test:', len(train_ids & test_ids))

# Extract gold entities from training set
train_gold_ents = set()
for l in train:
    if l['id'].startswith('p_'):
        for e in l.get('entities', []):
            if isinstance(e, str):
                train_gold_ents.add(e)

print(f'\nTraining gold unique entities: {len(train_gold_ents)}')
print(f'Training gold entity examples: {list(train_gold_ents)[:20]}')

# Count first 50 chars
ent_chars = set()
for e in train_gold_ents:
    for c in e[:50]:
        ent_chars.add(c)
print(f'\nTraining entity unique chars: {len(ent_chars)}')

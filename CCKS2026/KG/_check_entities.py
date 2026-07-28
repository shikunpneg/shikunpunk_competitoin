"""从训练集找好的示例"""
import json

with open('dataset/train.jsonl', encoding='utf-8') as f:
    lines = f.readlines()

print(f'总样本: {len(lines)}')

for line in lines:
    d = json.loads(line)
    if d.get('passage') and len(d['entities']) >= 8 and len(d['relations']) >= 5:
        print('=== 样本ID:', d.get('id'))
        print('=== Passage (前300字):', d['passage'][:300])
        print('=== 实体数:', len(d['entities']))
        print('=== 实体:', [e['name'] for e in d['entities']])
        print('=== 关系数:', len(d['relations']))
        for r in d['relations'][:5]:
            print(f"   {r['subject']} --{r['description']}--> {r['object']}")
        print()
        break

# 也看看实体类型统计
all_entities = []
for line in lines:
    d = json.loads(line)
    for e in d.get('entities', []):
        all_entities.append(e['name'])

# 看实体的共性
names = [e for e in all_entities]
print('=== 实体示例（前30）===')
print(names[:30])
print(f'总实体数: {len(names)}, 唯一实体数: {len(set(names))}')

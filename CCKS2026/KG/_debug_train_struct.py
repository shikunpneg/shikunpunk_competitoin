"""调试训练集实体结构"""
import json

with open('dataset/train.jsonl', encoding='utf-8') as f:
    lines = f.readlines()

# 看第一个样本的结构
d = json.loads(lines[0])
print('=== 第一个样本的 keys ===')
print(d.keys())
print()

print('=== entities 示例 ===')
print(type(d['entities']))
if d['entities']:
    print(type(d['entities'][0]))
    print(d['entities'][:5])
print()

print('=== relations 示例 ===')
print(type(d['relations']))
if d['relations']:
    print(type(d['relations'][0]))
    print(d['relations'][:3])

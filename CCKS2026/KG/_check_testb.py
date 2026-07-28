"""看 test_b 的 passage 风格"""
import json

with open('dataset/test_b.jsonl', encoding='utf-8') as f:
    lines = f.readlines()

print(f'总测试样本: {len(lines)}')
print('=== 分类统计 ===')
for i, line in enumerate(lines[:3]):
    d = json.loads(line)
    print(f'\n{i}: ID={d["id"]}, passage_len={len(d.get("passage",""))}, passage={d["passage"][:200]}')

# 看有没有图片样本
img_count = sum(1 for l in lines if json.loads(l).get('images'))
txt_count = sum(1 for l in lines if json.loads(l).get('passage'))
print(f'\n有passage的: {txt_count}')

"""找出文旅相关的训练样本"""
import json

with open('dataset/train.jsonl', encoding='utf-8') as f:
    lines = f.readlines()

# 找文旅关键词样本
tourism_keywords = ['村', '楼', '寺', '塔', '园', '桥', '湖', '山', '江', '河', '海', '岛', '景', '馆', '祠', '庙', '墓', '陵', '亭', '台', '阁', '古镇', '文物', '遗产', '旅游', '风景', '区']

found = []
for line in lines:
    d = json.loads(line)
    passage = d.get('passage', '')
    entities = d.get('entities', [])
    # 检查 passage 或 entities 里是否有文旅关键词
    for kw in tourism_keywords:
        if kw in passage or any(kw in e for e in entities):
            found.append(d)
            break
    if len(found) >= 5:
        break

for d in found:
    print(f"\n=== ID: {d['id']} ===")
    print(f"Passage: {d['passage'][:200]}...")
    print(f"实体({len(d['entities'])}): {d['entities'][:15]}...")
    print(f"关系({len(d['relations'])}):")
    for r in d['relations'][:6]:
        print(f"  {r['subject']} --{r['description'][:30]}--> {r['object']}")

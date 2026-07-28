"""找训练集中匹配 test_b 风格的样本做 few-shot"""
import json

with open('dataset/train.jsonl', encoding='utf-8') as f:
    lines = f.readlines()

# 我要找几个不同类型的优秀训练样本：
# 1. 文旅景点类（对应 test_b 的豫园类型）
# 2. 历史人物类（对应 test_b 的诸葛亮类型）
# 3. 长文本类（对应长 passage）

samples = {"tourism": [], "historical": [], "long": []}

for line in lines:
    d = json.loads(line)
    passage = d.get('passage', '')
    entities = d.get('entities', [])
    relations = d.get('relations', [])
    
    if len(entities) < 5 or len(relations) < 3:
        continue
    
    # 旅游景点类
    tourism_kw = ['村', '楼', '园', '寺', '塔', '湖', '山', '景', '馆', '古镇']
    tourism_score = sum(1 for kw in tourism_kw if kw in passage)
    if tourism_score >= 3 and not samples["tourism"]:
        samples["tourism"] = d
    
    # 历史人物类
    historical_kw = ['帝', '王', '皇', '将', '军', '朝', '代', '年']
    hist_score = sum(1 for kw in historical_kw if kw in passage)
    if hist_score >= 3 and not samples["historical"]:
        samples["historical"] = d
    
    # 长文本
    if len(passage) > 800 and not samples["long"]:
        samples["long"] = d
    
    if all(samples.values()):
        break

for category, d in samples.items():
    if d:
        print(f"\n{'='*60}")
        print(f"类别: {category} (ID: {d['id']}, {len(d['passage'])}字)")
        print(f"{'='*60}")
        print(f"段落: {d['passage'][:300]}...")
        print(f"\n实体 ({len(d['entities'])}): {d['entities'][:20]}...")
        print(f"\n关系 ({len(d['relations'])}):")
        for r in d['relations'][:8]:
            print(f"  \"{r['subject']}\" --\"{r['description']}\"--> \"{r['object']}\"")

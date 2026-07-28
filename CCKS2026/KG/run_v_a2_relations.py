"""A榜 v_a2 - 修 relations: few-shot + 严格 prompt"""
import os, sys, json, re, time
import requests

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE = r"E:\ccks\KG"
DATA_DIR = f"{BASE}/dataset"
TRAIN = f"{DATA_DIR}/train.jsonl"
CACHE = f"{BASE}/cache_a_v_a2"
os.makedirs(CACHE, exist_ok=True)

FEW_SHOT = [
    {
        "text": "金沙遗址是四川省继三星堆之后最为重大的考古新发现...",
        "entities": ["成都金沙遗址", "四川省", "三星堆"],
        "relations": [
            {"subject": "成都金沙遗址", "description": "所处的省份是", "object": "四川省"},
            {"subject": "成都金沙遗址", "description": "可能是古蜀国在商代晚期至西周时期的都邑所在地", "object": "三星堆"}
        ]
    },
    {
        "text": "吕不韦帮助为质于赵国的秦国王孙异人...",
        "entities": ["吕不韦", "子楚", "赵国", "秦国"],
        "relations": [
            {"subject": "吕不韦", "description": "帮助为质于赵国的秦国王孙异人", "object": "子楚"},
            {"subject": "子楚", "description": "为质于", "object": "赵国"},
            {"subject": "子楚", "description": "离开妻子和儿子回到", "object": "秦国"}
        ]
    },
    {
        "text": "徽派建筑是中国古代建筑风格之一，以白墙黛瓦、马头墙为特征...",
        "entities": ["徽派建筑", "白墙黛瓦", "马头墙"],
        "relations": [
            {"subject": "徽派建筑", "description": "以白墙黛瓦为特征", "object": "白墙黛瓦"},
            {"subject": "徽派建筑", "description": "以马头墙为特征", "object": "马头墙"}
        ]
    }
]


def build_few_shot_prompt(few_shot):
    examples = ""
    for i, ex in enumerate(few_shot, 1):
        ents = "、".join(ex['entities'])
        rels_str = json.dumps(ex['relations'], ensure_ascii=False)
        examples += f"\n[示例{i}]\n文本: {ex['text'][:200]}...\n实体列表: {ents}\n关系: {rels_str}\n"
    return examples


FEW_SHOT_PROMPT = build_few_shot_prompt(FEW_SHOT)


def llm_extract_relations_v2(text, entities, max_retries=2):
    if not entities or len(entities) < 2:
        return []
    if len(entities) > 25:
        entities = entities[:25]
    ents_quoted = ", ".join([f'"{e}"' for e in entities])
    prompt = f"""你是知识图谱构建专家。从文本中抽取实体之间的关系，输出严格的 JSON 格式。

要求:
1. subject 和 object 必须从给定的实体列表中选
2. description 描述 subject 和 object 之间的具体关系
3. 至少抽取 15-25 个关系，覆盖所有重要关联
4. 输出格式: {{"relations": [{{"subject": "<实体>", "description": "<关系>", "object": "<实体>"}}]}}

示例:
{FEW_SHOT_PROMPT}

现在请处理:
实体列表: [{ents_quoted}]
文本: {text[:1500]}

直接输出 JSON。"""
    for attempt in range(max_retries):
        try:
            r = requests.post("http://localhost:11434/api/generate",
                              json={"model": "qwen2.5:3b", "prompt": prompt, "stream": False,
                                    "options": {"temperature": 0.1, "num_predict": 2000}},
                              timeout=90)
            resp = r.json().get('response', '')
            if not resp:
                continue
            resp = re.sub(r'^```(?:json)?\s*', '', resp.strip(), flags=re.MULTILINE)
            resp = re.sub(r'\s*```\s*$', '', resp, flags=re.MULTILINE)
            m = re.search(r'\{[\s\S]*\}', resp)
            if m:
                d = json.loads(m.group())
                rels = d.get('relations', [])
                ent_set = set(entities)
                clean = []
                for rel in rels:
                    s = rel.get('subject', '').strip()
                    o = rel.get('object', '').strip()
                    desc = rel.get('description', '').strip()
                    if s in ent_set and o in ent_set and desc and s != o:
                        clean.append({'subject': s, 'description': desc, 'object': o})
                if clean:
                    return clean
        except Exception as e:
            time.sleep(0.5)
    return []


def main():
    print("=== A榜 v_a2: relations 优化 (few-shot) ===", flush=True)
    train = []
    with open(TRAIN, encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if d: train.append(d)
    p_data = [d for d in train if 'passage' in d]
    print(f"  训练: {len(train)}, passage: {len(p_data)}", flush=True)

    import jieba.posseg as pseg

    def quick_entities(text):
        ents = set()
        for d in p_data:
            for e in d.get('entities', []):
                if e in text and len(e) >= 2:
                    ents.add(e)
        for w, flag in pseg.cut(text):
            if flag in ('nr', 'ns', 'nt', 'nz') and len(w) >= 2:
                ents.add(w)
        for m in re.finditer(r'《([^》]+)》', text):
            ents.add(m.group(1))
        for m in re.finditer(r'\d{4}年(?:\d{1,2}月)?(?:\d{1,2}日)?', text):
            ents.add(m.group(0))
        return list(ents)[:30]

    from sklearn.model_selection import KFold
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    f1s = []
    for fold, (train_idx, val_idx) in enumerate(kf.split(p_data)):
        val_p = [p_data[i] for i in val_idx[:5]]
        tp, fp, fn = 0, 0, 0
        print(f"\n--- Fold{fold+1} (5 samples) ---", flush=True)
        for d in val_p:
            text = d['passage']
            gold_rels = d.get('relations', [])
            gold_set = set((r['subject'], r['object']) for r in gold_rels if r.get('subject') and r.get('object'))
            pred_ents = quick_entities(text)
            pred_rels = llm_extract_relations_v2(text, pred_ents)
            pred_set = set((r['subject'], r['object']) for r in pred_rels)
            tp += len(pred_set & gold_set)
            fp += len(pred_set - gold_set)
            fn += len(gold_set - pred_set)
            print(f"  {d['id']}: gold={len(gold_set)} pred={len(pred_set)} tp={len(pred_set & gold_set)}", flush=True)
        p = tp/(tp+fp+1e-9); r = tp/(tp+fn+1e-9)
        f1 = 2*p*r/(p+r+1e-9)
        f1s.append(f1)
        print(f"  Fold{fold+1}: P={p:.3f} R={r:.3f} F1={f1:.3f}", flush=True)

    avg_f1 = sum(f1s) / len(f1s)
    print(f"\n=== relations F1 5-fold (5 samples each) = {avg_f1:.3f} ===", flush=True)
    print(f"  各折: {[f'{f:.3f}' for f in f1s]}", flush=True)


if __name__ == '__main__':
    main()

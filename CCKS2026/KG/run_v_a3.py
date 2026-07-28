"""A榜 v_a3 - 完整提交 (v_a1 entities + v_a2 relations + 任务二众数)"""
import os, sys, json, re, csv, time
import requests
import jieba
import jieba.posseg as pseg
from collections import Counter

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE = r"E:\ccks\KG"
DATA_DIR = f"{BASE}/dataset"
TRAIN = f"{DATA_DIR}/train.jsonl"
TEST = f"{DATA_DIR}/test_a.jsonl"

# Few-shot
FEW_SHOT = [
    {"text": "金沙遗址是四川省继三星堆之后最为重大的考古新发现...",
     "entities": ["成都金沙遗址", "四川省", "三星堆"],
     "relations": [
        {"subject": "成都金沙遗址", "description": "所处的省份是", "object": "四川省"},
        {"subject": "成都金沙遗址", "description": "可能是古蜀国在商代晚期至西周时期的都邑所在地", "object": "三星堆"}]},
    {"text": "吕不韦帮助为质于赵国的秦国王孙异人...",
     "entities": ["吕不韦", "子楚", "赵国", "秦国"],
     "relations": [
        {"subject": "吕不韦", "description": "帮助为质于赵国的秦国王孙异人", "object": "子楚"},
        {"subject": "子楚", "description": "为质于", "object": "赵国"},
        {"subject": "子楚", "description": "离开妻子和儿子回到", "object": "秦国"}]},
    {"text": "徽派建筑是中国古代建筑风格之一，以白墙黛瓦、马头墙为特征...",
     "entities": ["徽派建筑", "白墙黛瓦", "马头墙"],
     "relations": [
        {"subject": "徽派建筑", "description": "以白墙黛瓦为特征", "object": "白墙黛瓦"},
        {"subject": "徽派建筑", "description": "以马头墙为特征", "object": "马头墙"}]}
]

FS_PROMPT = "\n".join([
    f"[示例{i+1}]\n文本: {ex['text'][:200]}...\n实体列表: {'、'.join(ex['entities'])}\n关系: {json.dumps(ex['relations'], ensure_ascii=False)}\n"
    for i, ex in enumerate(FEW_SHOT)
])


def llm_relations(text, entities, max_retries=2):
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
{FS_PROMPT}

现在请处理:
实体列表: [{ents_quoted}]
文本: {text[:1500]}

直接输出 JSON。"""
    for _ in range(max_retries):
        try:
            r = requests.post("http://localhost:11434/api/generate",
                              json={"model": "qwen2.5:3b", "prompt": prompt, "stream": False,
                                    "options": {"temperature": 0.1, "num_predict": 2000}},
                              timeout=90)
            resp = r.json().get('response', '')
            if not resp: continue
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
        except:
            time.sleep(0.5)
    return []


def jieba_entities(text, dict_set):
    ents = set()
    for e in dict_set:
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


def main():
    print("=== A榜 v_a3: 完整提交 (v_a1 + v_a2 + 任务二众数) ===", flush=True)

    train = []
    with open(TRAIN, encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if d: train.append(d)
    test = []
    with open(TEST, encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if d: test.append(d)
    print(f"  训练: {len(train)}, 测试: {len(test)}", flush=True)

    # 任务一词典
    p_train = [d for d in train if 'passage' in d]
    entity_dict = set()
    for d in p_train:
        for e in d.get('entities', []):
            if len(e) >= 2: entity_dict.add(e)
    for e in entity_dict: jieba.add_word(e)
    print(f"  词典: {len(entity_dict)}", flush=True)

    # 任务二众数
    t_train = [d for d in train if 'target_attrs' in d]
    type_default = {}
    for d in t_train:
        et = d.get('type', 'unknown')
        if et not in type_default:
            type_default[et] = d.get('target_attrs', {})

    # 推理
    p_test = [d for d in test if 'passage' in d]
    t_test = [d for d in test if 'media_paths' in d]
    print(f"  任务一: {len(p_test)}, 任务二: {len(t_test)}", flush=True)

    all_results = []

    # 任务一
    print("\n--- 任务一 (entities + relations v_a2) ---", flush=True)
    for i, s in enumerate(p_test):
        pid = s['id']
        text = s['passage']
        # entities: jieba 词典 + NER
        entities = jieba_entities(text, entity_dict)
        # relations: LLM v_a2
        relations = llm_relations(text, entities)
        all_results.append({'id': pid, 'entities': entities, 'relations': relations, 'target_attrs': {}})
        if (i+1) % 20 == 0 or i < 5:
            print(f"  [{i+1}/{len(p_test)}] {pid}: {len(entities)} ents, {len(relations)} rels", flush=True)

    # 任务二
    print("\n--- 任务二 (训练集众数) ---", flush=True)
    for s in t_test:
        pid = s['id']
        et = s.get('type', 'unknown')
        attrs = type_default.get(et, list(type_default.values())[0] if type_default else {})
        attrs = json.loads(json.dumps(attrs)) if attrs else {}
        all_results.append({'id': pid, 'entities': [], 'relations': [], 'target_attrs': attrs})

    # 写文件
    p_ents = sum(len(r['entities']) for r in all_results if r['id'].startswith('p_'))
    p_rels = sum(len(r['relations']) for r in all_results if r['id'].startswith('p_'))
    t_vf = sum(len(r['target_attrs'].get('visual_features', [])) for r in all_results if r['id'].startswith('t'))
    print(f"\n  任务一: {len(p_test)}条, 实体{p_ents} (avg {p_ents/max(1,len(p_test)):.1f}), 关系{p_rels} (avg {p_rels/max(1,len(p_test)):.1f})", flush=True)
    print(f"  任务二: {len(t_test)}条, vf {t_vf} (avg {t_vf/max(1,len(t_test)):.1f})", flush=True)

    OUT_CSV = f"{DATA_DIR}/submit_v_a3.csv"
    OUT_JSONL = f"{DATA_DIR}/submit_v_a3.jsonl"
    with open(OUT_JSONL, 'w', encoding='utf-8') as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(OUT_CSV, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(['id', 'entities', 'relations', 'target_attrs'])
        for r in all_results:
            w.writerow([r['id'],
                       json.dumps(r['entities'], ensure_ascii=False),
                       json.dumps(r['relations'], ensure_ascii=False),
                       json.dumps(r['target_attrs'], ensure_ascii=False)])

    print(f"\n  输出: {OUT_CSV}", flush=True)
    print(f"  输出: {OUT_JSONL}", flush=True)
    print(f"  === v_a3 完成 ===", flush=True)


if __name__ == '__main__':
    main()

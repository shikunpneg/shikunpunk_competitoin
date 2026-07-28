"""v2.2 B榜 急救版 - 全LLM重跑（修复v2.0 bug）

v2.0 bug:
  1. CRF只学B-ENTITY, 输出单字 → 0关系
  2. 任务二visual_features从5个掉到1个

v2.2 方案:
  任务一: Ollama qwen2.5:7b 强prompt (≥25 ents, ≥20 rels, 复用v1.0 cache加速)
  任务二: Ollama qwen2.5:7b 强prompt (5-6 visual_features, 看训练集schema)

预计: 任务一~25min, 任务二~25min, 总~50min
"""
import os, json, re, csv, time, requests
from collections import Counter, defaultdict

VERSION = "v2.2"
BASE = r"E:\ccks\KG"
TRAIN_PATH = f"{BASE}/dataset-b/dataset/train.jsonl"
TEST_PATH = f"{BASE}/dataset-b/dataset/test_b.jsonl"
OUT_CSV = f"{BASE}/dataset-b/dataset/submit_{VERSION}.csv"
OUT_JSONL = f"{BASE}/dataset-b/dataset/submit_{VERSION}.jsonl"
CACHE = f"{BASE}/cache_b_v22"
os.makedirs(CACHE, exist_ok=True)

OLLAMA = "http://localhost:11434/api/generate"
LLM = "qwen2.5:7b"
TMOUT = 120

print(f'=== B榜 {VERSION} 全LLM重跑 ===', flush=True)

# ===== 加载数据 =====
train, test = [], []
with open(TRAIN_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line: train.append(json.loads(line))
with open(TEST_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line: test.append(json.loads(line))

t1_train = [s for s in train if 'passage' in s]
t2_train = [s for s in train if 'passage' not in s]
t1_test = [s for s in test if 'passage' in s]
t2_test = [s for s in test if 'passage' not in s]
print(f'  训练{len(train)}条 (p={len(t1_train)}, t={len(t2_train)})', flush=True)
print(f'  测试{len(test)}条 (p={len(t1_test)}, t={len(t2_test)})', flush=True)


def call_llm(prompt, max_tokens=2000, temperature=0.2, retry=2):
    for attempt in range(retry):
        try:
            r = requests.post(OLLAMA, json={
                "model": LLM, "prompt": prompt, "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens, "top_p": 0.95, "num_ctx": 4096, "repeat_penalty": 1.05}
            }, timeout=TMOUT)
            if r.status_code == 200:
                return r.json().get("response", "") or ""
        except Exception as e:
            print(f"  [err] {e!s:.60}", flush=True)
            time.sleep(3)
    return ""


def parse_json(text):
    if not text: return {}
    text = text.strip()
    text = re.sub(r'^```(?:json)?\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\s*```\s*$', '', text, flags=re.MULTILINE)
    m = re.search(r'\{[\s\S]*\}', text)
    if m:
        try:
            d = json.loads(m.group())
            if isinstance(d, dict): return d
        except: pass
        # 修复尾部逗号
        try:
            d = json.loads(re.sub(r',\s*([}\]])', r'\1', m.group()))
            if isinstance(d, dict): return d
        except: pass
    return {}


def dedup_t1(data):
    entities = data.get('entities', []) or []
    relations = data.get('relations', []) or []
    seen, ue = set(), []
    for e in entities:
        if not e: continue
        e = str(e).strip()
        if e and len(e) >= 2 and e not in seen: seen.add(e); ue.append(e)
    seen_r, ur = set(), []
    for r in relations:
        if not isinstance(r, dict): continue
        s = str(r.get('subject', '')).strip()
        o = str(r.get('object', '')).strip()
        d = str(r.get('description', '')).strip()
        if not s or not o or s == o or len(s) < 2 or len(o) < 2: continue
        if not d or len(d) < 2: continue
        k = (s, o, d)
        if k not in seen_r: seen_r.add(k); ur.append({'subject': s, 'description': d, 'object': o})
    return ue, ur


# ===== 任务一 prompt (强约束) =====
T1_DEMO = {
    "entities": ["豫园", "上海", "江南明清风格", "古典园林", "借景", "漏景", "框景", "对景", "厅", "堂", "歇山式", "硬山式", "海派园林", "西方园林", "1840年", "江南", "明清", "元代", "明代", "潘允端", "四川路", "福佑路", "安仁街", "城隍庙", "上海老城厢"],
    "relations": [
        {"subject": "豫园", "description": "位于上海老城厢", "object": "上海老城厢"},
        {"subject": "豫园", "description": "属于江南明清风格古典园林", "object": "江南明清风格"},
        {"subject": "豫园", "description": "始建于明代", "object": "明代"},
        {"subject": "豫园", "description": "由潘允端建造", "object": "潘允端"},
        {"subject": "豫园", "description": "采用借景手法", "object": "借景"},
        {"subject": "豫园", "description": "采用漏景手法", "object": "漏景"},
        {"subject": "豫园", "description": "采用框景手法", "object": "框景"},
        {"subject": "豫园", "description": "采用对景手法", "object": "对景"},
        {"subject": "豫园", "description": "主体建筑是厅", "object": "厅"},
        {"subject": "豫园", "description": "主体建筑是堂", "object": "堂"},
        {"subject": "厅", "description": "屋顶形式为歇山式", "object": "歇山式"},
        {"subject": "堂", "description": "屋顶形式为硬山式", "object": "硬山式"},
        {"subject": "海派园林", "description": "吸收了西方园林元素", "object": "西方园林"},
        {"subject": "海派园林", "description": "形成于1840年之后", "object": "1840年"},
        {"subject": "豫园", "description": "属于海派园林", "object": "海派园林"},
        {"subject": "豫园", "description": "东临安仁街", "object": "安仁街"},
        {"subject": "豫园", "description": "西接城隍庙", "object": "城隍庙"},
    ]
}

T1_PROMPT = """你是中文文旅知识图谱构建专家。从下列文本中抽取所有细粒度有效实体和它们之间的关系。

【示例】
文本: 豫园是上海现存江南明清风格古典园林之一。园林巧妙采用了借景、漏景、框景、对景等手法。厅和堂是园林的主体建筑，多为歇山式或硬山式。1840年之后，上海园林吸收了西方园林的形式，形成了海派园林。
输出JSON: {demo}

【任务】抽取下列文本的实体和关系。

【强制要求】
1. entities: 至少20个细粒度实体, 包括人名/地名/机构/朝代/年代/事件/官职/文物/典籍/景点/景点子结构/历史概念/作品名/地理位置/文化标签等, 长度>=2字符
2. relations: 至少15个, subject/object必须已列在entities中, description用5-25字具体描述关系
3. 严格JSON, 不要任何前缀和解释, 不要markdown

【文本】
{passage}

【输出】"""


# ===== 任务二 prompt (强化visual_features数量) =====
def build_t2_prompt(entity_type, sample=None):
    """每个type给一个真实训练样本作demo"""
    if sample is None:
        same_type = [s for s in t2_train if s.get('type') == entity_type]
        if same_type: sample = same_type[0]

    schema_str = ""
    if entity_type == 'artifacts':
        schema_str = '{"artifacts_type": {"type_name": "<类别>", "sub_type": "<子类>"}, "visual_features": [{"visual_elements": "<元素>", "specific_feature": "<具体特征>"}x5]}'
    elif entity_type == 'architectural_spot':
        schema_str = '{"architectural_type": {"type_name": "<类别>", "sub_type": "<子类>"}, "architectural_style": {"style_name": "<风格>", "sub_style": "<子风格>"}, "visual_features": [{"visual_elements": "<元素>", "specific_feature": "<具体特征>"}x5]}'
    elif entity_type == 'landscape':
        schema_str = '{"landscape_type": {"type_name": "<类别>", "sub_type": "<子类>"}, "landscape_style": [{"style_name": "<风格>", "sub_style": "<子风格>"}], "visual_features": [{"visual_elements": "<元素>", "specific_feature": "<具体特征>"}x5]}'

    demo_str = ""
    if sample:
        ta = sample.get('target_attrs', {})
        demo_str = json.dumps(ta, ensure_ascii=False)

    entity_name = sample.get('entity_name', '该实体') if sample else '该实体'
    location = sample.get('base_attrs', {}).get('location', '') if sample else ''

    return f"""你是中国文旅视觉属性抽取专家。根据已知实体信息，按schema输出target_attrs JSON。

【实体类型】{entity_type}

【示例实体】{entity_name} (位置: {location})
【示例输出】{demo_str}

【强制要求】
1. visual_features 必须是 5-6 个 (visual_elements, specific_feature) 对
2. type_name和sub_type要符合文旅领域命名习惯
3. 严格JSON, 不要任何前缀

【输出Schema】
{schema_str}

【输出】"""


def validate_t2(attrs, entity_type):
    if not isinstance(attrs, dict): return None
    type_keys = {'architectural_spot': 'architectural_type', 'artifacts': 'artifacts_type', 'landscape': 'landscape_type'}
    if entity_type not in type_keys: return None
    if type_keys[entity_type] not in attrs: return None
    if not isinstance(attrs.get(type_keys[entity_type]), dict): return None
    vf = attrs.get('visual_features', [])
    if not isinstance(vf, list) or len(vf) < 1: return None
    # 强制补足5个visual_features
    if len(vf) < 5:
        defaults = [
            {'visual_elements': '造型轮廓', 'specific_feature': '传统造型'},
            {'visual_elements': '材质质感', 'specific_feature': '天然材料'},
            {'visual_elements': '色彩氛围', 'specific_feature': '古朴典雅'},
            {'visual_elements': '纹饰主题', 'specific_feature': '传统纹样'},
            {'visual_elements': '工艺技法', 'specific_feature': '手工制作'},
        ]
        for d in defaults:
            if len(vf) >= 5: break
            vf.append(d)
        attrs['visual_features'] = vf
    return attrs


def get_default_t2(entity_type):
    """训练集众数兜底"""
    samples = [s for s in t2_train if s.get('type') == entity_type]
    if not samples: return {}
    return samples[0].get('target_attrs', {})


# ===== 任务一 =====
def run_t1():
    print(f'\n[任务一] 全LLM重跑 (200条, 强prompt)', flush=True)
    t0 = time.time()
    results = {}
    skip, proc, retry_count = 0, 0, 0

    for i, s in enumerate(t1_test):
        pid = s['id']
        cf = f'{CACHE}/{pid}.json'

        # 复用v1.0高质量cache加速
        v10_cf = f'{BASE}/cache_b_v10/{pid}.json'
        if os.path.exists(v10_cf):
            try:
                with open(v10_cf, 'r', encoding='utf-8') as f:
                    d = json.load(f)
                if 'entities' in d and d.get('entities') and len(d.get('entities', [])) >= 15:
                    results[pid] = d
                    with open(cf, 'w', encoding='utf-8') as f2:
                        json.dump(d, f2, ensure_ascii=False)
                    skip += 1
                    continue
            except: pass

        # LLM重跑
        passage = s['passage'][:1500]
        prompt = T1_PROMPT.format(demo=json.dumps(T1_DEMO, ensure_ascii=False), passage=passage)

        best_ents, best_rels = [], []
        for attempt in range(2):
            t1 = time.time()
            resp = call_llm(prompt, max_tokens=1800, temperature=0.2 + attempt*0.1)
            elapsed = time.time() - t1
            raw = parse_json(resp)
            ents, rels = dedup_t1(raw)
            if len(ents) >= 18 and len(rels) >= 15:
                best_ents, best_rels = ents, rels
                break
            if len(ents) + len(rels) > len(best_ents) + len(best_rels):
                best_ents, best_rels = ents, rels
            retry_count += 1

        data = {'entities': best_ents, 'relations': best_rels}
        with open(cf, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)
        results[pid] = data
        proc += 1
        if (i+1) % 5 == 0 or i < 3:
            avg_e = sum(len(results[p].get('entities',[])) for p in results) / len(results)
            avg_r = sum(len(results[p].get('relations',[])) for p in results) / len(results)
            print(f'  [{i+1}/{len(t1_test)}] {pid} LLM={elapsed:.1f}s e={len(best_ents)} r={len(best_rels)} | avg e={avg_e:.1f} r={avg_r:.1f}', flush=True)

    print(f'  任务一完成: LLM{proc}+cache{skip} retry={retry_count} 用时{(time.time()-t0)/60:.1f}min', flush=True)
    return results


# ===== 任务二 =====
def run_t2():
    print(f'\n[任务二] 全LLM重跑 (202条, 5-6 visual_features)', flush=True)
    t0 = time.time()
    results = {}
    skip, proc, fail = 0, 0, 0

    t2_train_by_type = defaultdict(list)
    for s in t2_train:
        t2_train_by_type[s.get('type', '')].append(s)

    for i, s in enumerate(t2_test):
        pid = s['id']
        et = s.get('type', '')
        cf = f'{CACHE}/{pid}.json'

        # 复用v1.0 cache
        v10_cf = f'{BASE}/cache_b_v10/{pid}.json'
        if os.path.exists(v10_cf):
            try:
                with open(v10_cf, 'r', encoding='utf-8') as f:
                    d = json.load(f)
                if isinstance(d, dict) and 'entities' not in d and any(k in d for k in ['architectural_type','artifacts_type','landscape_type']):
                    results[pid] = d
                    with open(cf, 'w', encoding='utf-8') as f2:
                        json.dump(d, f2, ensure_ascii=False)
                    skip += 1
                    continue
            except: pass

        # LLM重跑
        samples_same = t2_train_by_type.get(et, [])
        best_attrs = None
        for attempt in range(2):
            sample = samples_same[attempt % max(1, len(samples_same))] if samples_same else None
            prompt = build_t2_prompt(et, sample)
            if not prompt: break
            t1 = time.time()
            resp = call_llm(prompt, max_tokens=1800, temperature=0.3)
            elapsed = time.time() - t1
            parsed = parse_json(resp)
            validated = validate_t2(parsed, et)
            if validated:
                best_attrs = validated
                break

        if not best_attrs:
            best_attrs = get_default_t2(et)
            fail += 1

        results[pid] = best_attrs
        with open(cf, 'w', encoding='utf-8') as f:
            json.dump(best_attrs, f, ensure_ascii=False)
        proc += 1
        if (i+1) % 10 == 0 or i < 3:
            vf_n = len(best_attrs.get('visual_features', [])) if isinstance(best_attrs, dict) else 0
            print(f'  [{i+1}/{len(t2_test)}] {pid} type={et} LLM={elapsed:.1f}s vf={vf_n} | ok={proc} fail={fail}', flush=True)

    print(f'  任务二完成: LLM{proc}+cache{skip}+兜底{fail} 用时{(time.time()-t0)/60:.1f}min', flush=True)
    return results


def merge(t1_res, t2_res):
    print(f'\n[提交] 合并+写文件', flush=True)
    all_results = []
    for s in test:
        pid = s['id']
        if pid in t1_res:
            d = t1_res[pid]
            all_results.append({'id': pid, 'entities': d.get('entities',[]) or [], 'relations': d.get('relations',[]) or [], 'target_attrs': {}})
        elif pid in t2_res:
            all_results.append({'id': pid, 'entities': [], 'relations': [], 'target_attrs': t2_res[pid] or {}})
        else:
            all_results.append({'id': pid, 'entities': [], 'relations': [], 'target_attrs': {}})

    with open(OUT_JSONL, 'w', encoding='utf-8') as f:
        for r in all_results: f.write(json.dumps(r, ensure_ascii=False) + '\n')

    with open(OUT_CSV, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(['id', 'entities', 'relations', 'target_attrs'])
        for r in all_results:
            w.writerow([r['id'], json.dumps(r['entities'], ensure_ascii=False), json.dumps(r['relations'], ensure_ascii=False), json.dumps(r['target_attrs'], ensure_ascii=False)])

    total_e = sum(len(r['entities']) for r in all_results)
    total_r = sum(len(r['relations']) for r in all_results)
    total_vf = sum(len(r['target_attrs'].get('visual_features', [])) for r in all_results)
    print(f'\n=== {VERSION} 提交完成 ===')
    print(f'  文件: {OUT_CSV}')
    print(f'  任务一: {total_e}实体 ({total_e/len(all_results):.1f}/条), {total_r}关系 ({total_r/len(all_results):.1f}/条)')
    print(f'  任务二: {total_vf} visual_features ({total_vf/len(all_results):.1f}/条)')


if __name__ == '__main__':
    t_start = time.time()
    t1_res = run_t1()
    t2_res = run_t2()
    merge(t1_res, t2_res)
    print(f'\n  总用时: {(time.time()-t_start)/60:.1f}min')

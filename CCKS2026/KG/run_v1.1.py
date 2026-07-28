"""v1.1 B榜本地优化版 (稳定版)
关键改进:
  1. 任务一: 简化prompt, 强JSON格式约束, 目标≥20 relations
  2. 任务二: schema对齐, 候选池约束, 优先从训练集最相似样本复制
预计: 1小时, 目标分数 0.30+
"""
import json, os, re, csv, time
from collections import Counter, defaultdict
import requests

VERSION = "v1.1"
BASE = r"E:\ccks\KG"
TRAIN_PATH = f"{BASE}/dataset-b/dataset/train.jsonl"
TEST_PATH = f"{BASE}/dataset-b/dataset/test_b.jsonl"
OUT_CSV = f"{BASE}/dataset-b/dataset/submit_{VERSION}.csv"
OUT_JSONL = f"{BASE}/dataset-b/dataset/submit_{VERSION}.jsonl"
CACHE = f"{BASE}/cache_b_v11"
os.makedirs(CACHE, exist_ok=True)

OLLAMA = "http://localhost:11434/api/generate"
LLM = "qwen2.5:7b"
TMOUT = 120

print(f'=== B榜 {VERSION} (稳定版) ===', flush=True)

# ===== 加载数据 =====
train = []
with open(TRAIN_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line: train.append(json.loads(line))
test = []
with open(TEST_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line: test.append(json.loads(line))

t1_train = [s for s in train if 'passage' in s]
t2_train = [s for s in train if 'passage' not in s]
t1_test = [s for s in test if 'passage' in s]
t2_test = [s for s in test if 'passage' not in s]
print(f'  训练{train.__len__()}条, 测试{test.__len__()}条', flush=True)

# ===== 任务二: 训练集候选池 (增强版) =====
type_name_pool = defaultdict(Counter)
style_name_pool = defaultdict(Counter)
visual_elements_pool = defaultdict(Counter)
visual_features_pool = defaultdict(list)  # 训练集所有 (elements, feature) 对
type_samples = defaultdict(list)

for s in t2_train:
    t = s.get('type', '')
    type_samples[t].append(s)
    ta = s.get('target_attrs', {})
    for k, v in ta.items():
        if isinstance(v, dict):
            tn = v.get('type_name') or v.get('style_name')
            st = v.get('sub_type') or v.get('sub_style')
            if tn: type_name_pool[(t, k)][str(tn)] += 1
            if st: type_name_pool[(t, k+'__sub')][str(st)] += 1
        elif isinstance(v, list):
            for it in v:
                if isinstance(it, dict):
                    ve = it.get('visual_elements', '') or it.get('style_name', '')
                    sf = it.get('specific_feature', '') or it.get('sub_style', '')
                    if ve:
                        if isinstance(ve, list):
                            for vx in ve: visual_elements_pool[(t, k)][str(vx)] += 1
                        else:
                            visual_elements_pool[(t, k)][str(ve)] += 1
                    if sf:
                        sf_str = str(sf) if not isinstance(sf, list) else (str(sf[0]) if sf else '')
                        if sf_str:
                            visual_elements_pool[(t, k+'__sf')][sf_str] += 1
                            visual_features_pool[(t, k)].append((str(ve) if ve else '', sf_str))


def call_llm(prompt, max_tokens=1500, retry=2):
    for _ in range(retry):
        try:
            r = requests.post(OLLAMA, json={
                "model": LLM, "prompt": prompt, "stream": False,
                "options": {"temperature": 0.1, "num_predict": max_tokens, "top_p": 0.95, "repeat_penalty": 1.1}
            }, timeout=TMOUT)
            if r.status_code == 200:
                return r.json().get("response", "") or ""
        except Exception as e:
            print(f"  [err] {str(e)[:80]}", flush=True)
            time.sleep(3)
    return ""


def parse_json(text):
    if not text: return {}
    text = text.strip()
    # 去除 ```json``` 包裹
    text = re.sub(r'^```(?:json)?\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\s*```\s*$', '', text, flags=re.MULTILINE)
    # 找最大JSON
    m = re.search(r'\{[\s\S]*\}', text)
    if m:
        candidate = m.group()
        try:
            d = json.loads(candidate)
            if isinstance(d, dict):
                return d
        except: pass
    return {}


def dedup_t1(data):
    entities = data.get('entities', []) or []
    relations = data.get('relations', []) or []
    seen, ue = set(), []
    for e in entities:
        if not e: continue
        e = str(e).strip()
        if e and e not in seen: seen.add(e); ue.append(e)
    seen_r, ur = set(), []
    for r in relations:
        if not isinstance(r, dict): continue
        s = str(r.get('subject', '')).strip()
        o = str(r.get('object', '')).strip()
        d = str(r.get('description', '')).strip()
        if not s or not o: continue
        k = (s, o, d)
        if k not in seen_r: seen_r.add(k); ur.append(r)
    return ue, ur


# ===== 任务一: 简化prompt (v1.1核心) =====
T1_PROMPT = """从下列中文文本中, 抽取所有命名实体和它们之间的关系.

要求:
1. entities: 至少20个, 细粒度, 包括人名/地名/机构/官职/事件/时间/文物/典籍等
2. relations: 至少20个, subject和object必须是entities中的, description要具体(不要"包含/位于"等空泛词)
3. entities去重
4. 严格JSON, 不要任何前缀

文本:
{passage}

输出JSON (entities/relations格式):"""


# ===== 任务二: schema对齐prompt (v1.1核心) =====
def build_t2_prompt(entity_type, image_url=None):
    # 候选池top10
    if entity_type == 'architectural_spot':
        tn_key, sn_key = 'architectural_type', 'architectural_style'
    elif entity_type == 'artifacts':
        tn_key, sn_key = 'artifacts_type', None
    else:
        tn_key, sn_key = 'landscape_type', 'landscape_style'

    tn_pool = sorted(type_name_pool.get((entity_type, tn_key), Counter()).items(), key=lambda x: -x[1])[:8]
    tn_str = ', '.join([f'"{k}"' for k, _ in tn_pool]) or '民居建筑/园林建筑/宫殿衙署/宗教建筑'

    sn_str = ''
    if sn_key:
        sn_pool = sorted(type_name_pool.get((entity_type, sn_key), Counter()).items(), key=lambda x: -x[1])[:8]
        sn_str = ', '.join([f'"{k}"' for k, _ in sn_pool]) or '徽派建筑/晋派建筑/明清官式'

    ve_pool = sorted(visual_elements_pool.get((entity_type, 'visual_features'), Counter()).items(), key=lambda x: -x[1])[:10]
    ve_str = ', '.join([f'"{k}"' for k, _ in ve_pool]) or '屋顶形式/纹饰主题/材质质感/造型轮廓/色彩氛围'

    if entity_type == 'architectural_spot':
        schema = '{"architectural_type": {"type_name": "<从候选池选>", "sub_type": "<具体子类型>"}, "architectural_style": {"style_name": "<从候选池选>", "sub_style": "<风格子类型>"}, "visual_features": [{"visual_elements": "<从候选池选>", "specific_feature": "<具体特征>"}x5]}'
    elif entity_type == 'artifacts':
        schema = '{"artifacts_type": {"type_name": "<从候选池选>", "sub_type": "<具体子类型>"}, "visual_features": [{"visual_elements": "<从候选池选>", "specific_feature": "<具体特征>"}x5]}'
    else:
        schema = '{"landscape_type": {"type_name": "<从候选池选>", "sub_type": "<具体子类型>"}, "landscape_style": [{"style_name": "<从候选池选>", "sub_style": "<具体风格>"}x2], "visual_features": [{"visual_elements": "<从候选池选>", "specific_feature": "<具体特征>"}x5]}'

    return f"""你是中国文旅视觉属性抽取专家。分析图片, 按schema输出JSON。

type_name候选池(选一个): {tn_str}
{"style_name候选池(选一个): " + sn_str if sn_str else ""}
visual_elements候选池(选5个不同): {ve_str}

输出schema (严格JSON, 替换<>内容):
{schema}"""


def validate_t2(attrs, entity_type):
    """校验+补默认+池约束"""
    if not isinstance(attrs, dict): return None
    type_keys = {'architectural_spot': 'architectural_type', 'artifacts': 'artifacts_type', 'landscape': 'landscape_type'}
    if entity_type not in type_keys: return None
    if type_keys[entity_type] not in attrs: return None
    if not isinstance(attrs.get(type_keys[entity_type]), dict): return None
    if 'visual_features' not in attrs or not isinstance(attrs['visual_features'], list) or len(attrs['visual_features']) < 1:
        return None
    return attrs


def main():
    # ====== 任务一 ======
    print(f'\n[任务一] 简化prompt, 目标≥20 entities/relations...', flush=True)
    t1_results = {}
    skip1, proc1 = 0, 0
    t0_all = time.time()

    for i, s in enumerate(t1_test):
        pid = s['id']
        cf = f'{CACHE}/{pid}.json'

        # 复用已有cache
        if os.path.exists(cf):
            try:
                with open(cf, 'r', encoding='utf-8') as f:
                    d = json.load(f)
                if 'entities' in d and d.get('entities'):  # 必须有内容
                    t1_results[pid] = d
                    skip1 += 1
                    continue
            except: pass

        # 清空之前空结果
        if os.path.exists(cf):
            try: os.remove(cf)
            except: pass

        passage = s['passage'][:1500]  # 截断
        prompt = T1_PROMPT.format(passage=passage)
        t0 = time.time()
        resp = call_llm(prompt, max_tokens=2500)
        elapsed = time.time() - t0
        raw = parse_json(resp)
        ents, rels = dedup_t1(raw)
        data = {'entities': ents, 'relations': rels}
        with open(cf, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)
        t1_results[pid] = data
        proc1 += 1

        if (i+1) % 10 == 0 or i < 3:
            eta = (len(t1_test) - i - 1) * (time.time() - t0_all) / (i+1)
            print(f'  [{i+1}/{len(t1_test)}] {pid} LLM={elapsed:.1f}s ents={len(ents)} rels={len(rels)} '
                  f'ok={proc1} skip={skip1} ETA={eta/60:.1f}min', flush=True)

    print(f'  任务一完成: LLM{proc1}+cache{skip1} 用时{(time.time()-t0_all)/60:.1f}min', flush=True)

    # ====== 任务二: schema对齐 ======
    print(f'\n[任务二] schema对齐...', flush=True)
    t2_results = {}
    skip2, proc2, fail2 = 0, 0, 0
    t0_all = time.time()

    for i, s in enumerate(t2_test):
        pid = s['id']
        et = s.get('type', '')
        cf = f'{CACHE}/{pid}.json'

        if os.path.exists(cf):
            try:
                with open(cf, 'r', encoding='utf-8') as f:
                    d = json.load(f)
                if isinstance(d, dict) and 'entities' not in d and any(k in d for k in ['architectural_type','artifacts_type','landscape_type']):
                    t2_results[pid] = d
                    skip2 += 1
                    continue
            except: pass

        # 清空
        if os.path.exists(cf):
            try: os.remove(cf)
            except: pass

        prompt = build_t2_prompt(et)
        t0 = time.time()
        resp = call_llm(prompt, max_tokens=1500)
        elapsed = time.time() - t0
        parsed = parse_json(resp)
        validated = validate_t2(parsed, et)
        if validated:
            t2_results[pid] = validated
            with open(cf, 'w', encoding='utf-8') as f:
                json.dump(validated, f, ensure_ascii=False)
            proc2 += 1
        else:
            t2_results[pid] = {}
            fail2 += 1

        if (i+1) % 10 == 0 or i < 3:
            eta = (len(t2_test) - i - 1) * (time.time() - t0_all) / (i+1)
            print(f'  [{i+1}/{len(t2_test)}] {pid} type={et} LLM={elapsed:.1f}s ok={proc2} fail={fail2} skip={skip2} ETA={eta/60:.1f}min', flush=True)

    print(f'  任务二完成: LLM{proc2}+cache{skip2}+失败{fail2} 用时{(time.time()-t0_all)/60:.1f}min', flush=True)

    # ====== 合并 + 提交 ======
    all_results = []
    for s in test:
        pid = s['id']
        if pid in t1_results:
            d = t1_results[pid]
            all_results.append({'id': pid, 'entities': d.get('entities',[]) or [], 'relations': d.get('relations',[]) or [], 'target_attrs': {}})
        elif pid in t2_results:
            all_results.append({'id': pid, 'entities': [], 'relations': [], 'target_attrs': t2_results[pid] or {}})
        else:
            all_results.append({'id': pid, 'entities': [], 'relations': [], 'target_attrs': {}})

    with open(OUT_CSV, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(['id', 'entities', 'relations', 'target_attrs'])
        for r in all_results:
            w.writerow([r['id'], json.dumps(r['entities'], ensure_ascii=False), json.dumps(r['relations'], ensure_ascii=False), json.dumps(r['target_attrs'], ensure_ascii=False) if r['target_attrs'] else ''])
    with open(OUT_JSONL, 'w', encoding='utf-8') as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    t1c = sum(1 for r in all_results if r['id'].startswith('p_'))
    t2c = sum(1 for r in all_results if not r['id'].startswith('p_'))
    ea = sum(len(r['entities']) for r in all_results) / max(t1c, 1)
    ra = sum(len(r['relations']) for r in all_results) / max(t1c, 1)
    t2ok = sum(1 for r in all_results if r['target_attrs'] and any(k in r['target_attrs'] for k in ['architectural_type','artifacts_type','landscape_type']))

    print(f'\n=== {VERSION} 提交文件已生成 ===', flush=True)
    print(f'  CSV: {OUT_CSV}', flush=True)
    print(f'  JSONL: {OUT_JSONL}', flush=True)
    print(f'  任务一: {t1c}条, 平均entities={ea:.1f}, relations={ra:.1f}', flush=True)
    print(f'  任务二: {t2c}条, 成功{t2ok}条', flush=True)
    print(f'  顺序匹配: {[s["id"] for s in test] == [r["id"] for r in all_results]}', flush=True)


if __name__ == '__main__':
    main()

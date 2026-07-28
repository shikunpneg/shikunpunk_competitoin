# ================== Cell 6: 任务一 - 实体关系抽取 ==================
import json, re, time, os

def build_t1_prompt(passage, fewshot):
    """任务一prompt: 实体关系抽取, 14B模型+3-shot"""
    ex_text = ""
    for i, s in enumerate(fewshot):
        ex = s
        ents = ex.get('entities', [])[:20]
        rels = ex.get('relations', [])[:8]
        ex_text += f"""
【示例{i+1}】
文本: {ex['passage'][:800]}
输出: {{"entities": {json.dumps(ents, ensure_ascii=False)}, "relations": {json.dumps(rels, ensure_ascii=False)}}}
"""
    return f"""你是中文实体关系抽取专家。请从给定文本中提取所有命名实体和它们之间的语义关系。

{ex_text}

【任务】
文本: {passage}

请严格按JSON格式输出(不要任何解释文字):
{{"entities": ["实体1", "实体2", ...], "relations": [{{"subject": "实体1", "description": "关系描述", "object": "实体2"}}, ...]}}

要求:
1. entities: 至少15个, 细粒度, 包括人名/地名/机构/事件/时间等
2. relations: 至少8个, 仅限文本中明确表述的语义关系
3. entities要去重
4. 严格JSON, 不要任何前缀文字
"""


def parse_json_t1(text):
    if not text: return {}
    text = text.strip()
    # 去除 ```json``` 包裹
    text = re.sub(r'^```(?:json)?\s*', '', text)
    text = re.sub(r'\s*```\s*$', '', text)
    try:
        d = json.loads(text)
        if isinstance(d, dict) and 'entities' in d:
            return d
    except: pass
    m = re.search(r'\{[\s\S]*\}', text)
    if m:
        try:
            return json.loads(m.group())
        except: pass
    return {}


def dedup_t1(data):
    entities = data.get('entities', []) or []
    relations = data.get('relations', []) or []
    seen, ue = set(), []
    for e in entities:
        if not e: continue
        e = str(e).strip()
        if e and e not in seen:
            seen.add(e); ue.append(e)
    seen_r, ur = set(), []
    for r in relations:
        if not isinstance(r, dict): continue
        s = str(r.get('subject', '')).strip()
        o = str(r.get('object', '')).strip()
        d = str(r.get('description', '')).strip()
        if not s or not o: continue
        k = (s, o, d)
        if k not in seen_r:
            seen_r.add(k); ur.append(r)
    return ue, ur


def call_t1(passage, max_new_tokens=2000):
    """调用14B模型"""
    prompt = build_t1_prompt(passage, T1_FEWSHOT)
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer_t1.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer_t1(text, return_tensors="pt", truncation=True, max_length=16000).to(model_t1.device)

    with torch.no_grad():
        out = model_t1.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            repetition_penalty=1.05,
        )
    gen = out[0][len(inputs.input_ids[0]):]
    return tokenizer_t1.decode(gen, skip_special_tokens=True)


# === 主循环 ===
print(f"\n[任务一] {len(t1_samples)}条 passage, 14B模型...")
t1_results = {}
skipped, processed = 0, 0
t_start = time.time()

for i, s in enumerate(t1_samples):
    pid = s['id']
    cache_file = f"{CACHE_DIR}/{pid}.json"

    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                d = json.load(f)
            if 'entities' in d:
                t1_results[pid] = d
                skipped += 1
                continue
        except: pass

    try:
        t0 = time.time()
        resp = call_t1(s['passage'])
        elapsed = time.time() - t0
        raw = parse_json_t1(resp)
        ents, rels = dedup_t1(raw)
        data = {"entities": ents, "relations": rels}
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)
        t1_results[pid] = data
        processed += 1

        if (i+1) % 10 == 0 or i < 3:
            eta = (len(t1_samples) - i - 1) * (time.time() - t_start) / (i+1)
            print(f"  [{i+1}/{len(t1_samples)}] {pid} LLM={elapsed:.1f}s "
                  f"ents={len(ents)} rels={len(rels)} ok={processed} skip={skipped} "
                  f"ETA={eta/60:.1f}min", flush=True)
    except Exception as e:
        print(f"  [{pid}] 错误: {e}", flush=True)
        t1_results[pid] = {"entities": [], "relations": []}

print(f"\n✓ 任务一完成: LLM {processed}条 + 复用 {skipped}条, 用时 {(time.time()-t_start)/60:.1f}min")

# 释放显存准备任务二
del model_t1
torch.cuda.empty_cache()
print(f"显存: {torch.cuda.memory_allocated()/1024**3:.1f}GB")

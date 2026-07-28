"""v1.0 阶段1: 只跑子任务一 (用Ollama qwen2.5:7b)
"""
import json
import os
import re
import csv
import time
import requests
from collections import Counter, defaultdict

VERSION = "v1.0"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(BASE_DIR, "dataset-b", "dataset", "train.jsonl")
TEST_PATH = os.path.join(BASE_DIR, "dataset-b", "dataset", "test_b.jsonl")
CACHE_DIR = os.path.join(BASE_DIR, "cache_b_v10")
os.makedirs(CACHE_DIR, exist_ok=True)

OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "qwen2.5:7b"
TIMEOUT = 60

T1_PROMPT = """你是中文实体关系抽取专家。请从以下文本中提取所有命名实体和它们之间的关系。

文本：
{passage}

请严格按以下JSON格式输出（不要任何解释文字）：
{{"entities": ["实体1", "实体2", ...], "relations": [{{"subject": "实体1", "description": "关系描述", "object": "实体2"}}, ...]}}

要求：
1. entities必须真实出现在文本中，尽可能多地提取（不少于15个）
2. entities要细粒度
3. relations只抽取文本中明确表述的语义关系（不少于8个）
4. 提取覆盖：人名、地名、机构名、事件名、时间等所有具体实体
5. entities要去重
6. 只输出当前文本的实体"""


def call_llm(prompt, retry=2):
    for attempt in range(retry):
        try:
            r = requests.post(
                OLLAMA_URL,
                json={
                    "model": LLM_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.1, "num_predict": 2000, "top_p": 0.9}
                },
                timeout=TIMEOUT
            )
            if r.status_code == 200:
                return r.json().get("response", "") or ""
        except Exception as e:
            print(f"  [LLM err] {e}", flush=True)
            time.sleep(2)
    return ""


def parse_json(response):
    if response is None: return {}
    response = response.strip()
    if not response: return {}
    try:
        d = json.loads(response)
        if isinstance(d, dict): return d
    except: pass
    m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
    if m:
        try: return json.loads(m.group(1))
        except: pass
    m = re.search(r'\{.*\}', response, re.DOTALL)
    if m:
        try: return json.loads(m.group())
        except: pass
    return {}


def dedup(data):
    entities = data.get("entities", []) or []
    relations = data.get("relations", []) or []
    seen = set()
    ue = []
    for e in entities:
        if e is None: continue
        e = str(e).strip()
        if e and e not in seen:
            seen.add(e)
            ue.append(e)
    seen_r = set()
    ur = []
    for r in relations:
        if not isinstance(r, dict): continue
        s = (r.get("subject") or "").strip() if r.get("subject") else ""
        o = (r.get("object") or "").strip() if r.get("object") else ""
        d = (r.get("description") or "").strip() if r.get("description") else ""
        if not s or not o: continue
        k = (s, o, d)
        if k not in seen_r:
            seen_r.add(k)
            ur.append(r)
    return ue, ur


def main():
    print(f'\n[阶段1] 任务一: {LLM_MODEL}', flush=True)
    test_samples = []
    with open(TEST_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            test_samples.append(json.loads(line))
    t1_samples = [s for s in test_samples if 'passage' in s]
    print(f'  total passage: {len(t1_samples)}', flush=True)

    skipped = 0
    processed = 0
    for i, s in enumerate(t1_samples):
        pid = s['id']
        cache_file = os.path.join(CACHE_DIR, f"{pid}.json")

        # 检查cache
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                if 'entities' in data:
                    skipped += 1
                    continue
            except: pass

        # LLM处理
        passage = s['passage']
        prompt = T1_PROMPT.format(passage=passage[:1500])
        t0 = time.time()
        resp = call_llm(prompt)
        elapsed = time.time() - t0
        raw = parse_json(resp)
        ents, rels = dedup(raw)
        data = {"entities": ents, "relations": rels}
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)
        processed += 1
        print(f'  [{i+1}/{len(t1_samples)}] {pid} LLM={elapsed:.1f}s ents={len(ents)} rels={len(rels)} cache={skipped}', flush=True)

    print(f'\n阶段1完成: 处理 {processed} 条, 跳过cache {skipped} 条', flush=True)


if __name__ == '__main__':
    main()

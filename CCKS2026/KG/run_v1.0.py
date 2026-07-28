"""v1.0 - B榜专用方案 (修复版)
- 子任务一: 读取已有cache，如果没有则LLM
- 子任务二: 用Qwen2.5-VL-3B
- 加速: 图片resize + 减小max_tokens
"""
import json
import os
import re
import csv
import time
import torch
import requests
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from PIL import Image
from io import BytesIO
from collections import Counter, defaultdict

VERSION = "v1.0"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(BASE_DIR, "dataset-b", "dataset", "train.jsonl")
TEST_PATH = os.path.join(BASE_DIR, "dataset-b", "dataset", "test_b.jsonl")
OUTPUT_CSV = os.path.join(BASE_DIR, "dataset-b", "dataset", f"submit_{VERSION}.csv")
OUTPUT_JSONL = os.path.join(BASE_DIR, "dataset-b", "dataset", f"submit_{VERSION}.jsonl")
MODEL_PATH = "E:/models/Qwen2.5-VL-3B-Instruct"
CACHE_DIR = os.path.join(BASE_DIR, "cache_b_v10")
os.makedirs(CACHE_DIR, exist_ok=True)

OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "qwen2.5:7b"
TIMEOUT = 60


print('=' * 60)
print(f'CCKS 2026 B榜 v{VERSION}')
print('=' * 60)

# 加载模型
print('加载 Qwen2.5-VL-3B ...')
processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
print('模型加载完成! 设备:', model.device)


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


T2_PROMPTS = {
    "architectural_spot": """请仔细观察这张中国建筑图片。识别建筑类型、风格和视觉特征。

请严格按以下JSON格式输出（仅输出JSON）：
{
  "architectural_type": {
    "type_name": "建筑类型(中文，从以下选: 民居建筑/园林建筑/宫殿衙署/宗教建筑/祭祀坛庙/纪念性建筑/近现代建筑)",
    "sub_type": "具体子类型(中文，如: 皇家宫殿/私家园林/土楼围屋/民间祠堂/四合院/纪念性建筑/庙宇/塔/桥梁)"
  },
  "architectural_style": {
    "style_name": "建筑风格(中文，从以下选: 徽派建筑/晋派建筑/江南园林/藏式建筑/闽派建筑/岭南建筑/川西民居/客家建筑/明清官式/现代建筑)",
    "sub_style": "风格子类型(中文)"
  },
  "visual_features": [
    {"visual_elements": "视觉类别(中文)", "specific_feature": "具体特征(中文)"},
    ...至少5条
  ]
}""",

    "artifacts": """请仔细观察这张中国文物图片。识别文物类别和视觉特征。

请严格按以下JSON格式输出（仅输出JSON）：
{
  "artifacts_type": {
    "type_name": "文物类别(中文，从以下选: 陶瓷器/文房用具/书画/雕塑造像/金属器/漆器/家具/玉石器)",
    "sub_type": "具体子类型(中文)"
  },
  "visual_features": [
    {"visual_elements": "视觉类别(中文)", "specific_feature": "具体特征(中文)"},
    ...至少5条
  ]
}""",

    "landscape": """请仔细观察这张自然景观图片。识别景观类型、风格和视觉特征。

请严格按以下JSON格式输出（仅输出JSON）：
{
  "landscape_type": {
    "type_name": "景观大类(中文，从以下选: 地质奇观/水域风光/天象季相景观/生态景观/名山胜岳)",
    "sub_type": "具体子类型(中文)"
  },
  "landscape_style": [
    {"style_name": "景观维度(中文)", "sub_style": "具体风格(中文)"},
    ...至少2条
  ],
  "visual_features": [
    {"visual_elements": "视觉类别(中文)", "specific_feature": "具体特征(中文)"},
    ...至少5条
  ]
}"""
}


def call_llm_ollama(prompt, retry=2):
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
                resp = r.json().get("response", "") or ""
                return resp
        except Exception as e:
            print(f"  [LLM err] {e}", flush=True)
            time.sleep(2)
    return ""


def parse_json(response):
    if response is None:
        return {}
    response = response.strip()
    if not response:
        return {}
    try:
        d = json.loads(response)
        if isinstance(d, dict):
            return d
    except:
        pass
    m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except:
            pass
    m = re.search(r'\{.*\}', response, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except:
            pass
    return {}


def dedup_llm_result(data):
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


def call_vl(image_url, entity_type, retry=2):
    if entity_type not in T2_PROMPTS:
        return {}
    prompt = T2_PROMPTS[entity_type]
    for attempt in range(retry):
        try:
            r = requests.get(image_url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code != 200:
                continue
            image = Image.open(BytesIO(r.content)).convert("RGB")
            max_size = 768
            if max(image.size) > max_size:
                ratio = max_size / max(image.size)
                new_size = (int(image.size[0] * ratio), int(image.size[1] * ratio))
                image = image.resize(new_size, Image.LANCZOS)

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt}
                    ]
                }
            ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to(model.device)

            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=1200,
                    do_sample=False,
                    temperature=1.0
                )
            gen_ids = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
            out = processor.batch_decode(gen_ids, skip_special_tokens=True)[0] or ""
            return parse_json(out)
        except Exception as e:
            print(f"  [VL err] {e}, retry {attempt+1}", flush=True)
            time.sleep(2)
    return {}


def load_type_stats():
    type_stats = defaultdict(lambda: defaultdict(Counter))
    with open(TRAIN_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            s = json.loads(line)
            if 'passage' in s: continue
            t = s['type']
            ta = s.get('target_attrs', {})
            for k, v in ta.items():
                if isinstance(v, dict):
                    tn = v.get('type_name','') or v.get('style_name','')
                    st = v.get('sub_type','') or v.get('sub_style','')
                    if isinstance(tn, str) and tn: type_stats[t][k+'_name'].update([tn])
                    if isinstance(st, str) and st: type_stats[t][k+'_sub'].update([st])
                elif isinstance(v, list):
                    for it in v:
                        if isinstance(it, dict):
                            ve = it.get('visual_elements','') or it.get('style_name','')
                            sf = it.get('specific_feature','') or it.get('sub_style','')
                            if isinstance(ve, str) and ve: type_stats[t][k+'_elem'].update([ve])
                            if isinstance(sf, str) and sf: type_stats[t][k+'_feat'].update([sf])
    return type_stats


def template_fallback(entity_type, type_stats):
    stats = type_stats.get(entity_type, {})
    if entity_type == "architectural_spot":
        tn = stats.get("architectural_type_name", Counter()).most_common(1)
        st = stats.get("architectural_type_sub", Counter()).most_common(1)
        sn = stats.get("architectural_style_name", Counter()).most_common(1)
        ss = stats.get("architectural_style_sub", Counter()).most_common(1)
        elems = stats.get("visual_features_elem", Counter()).most_common(5)
        feats = stats.get("visual_features_feat", Counter()).most_common(5)
        n = max(len(elems), len(feats), 5)
        return {
            "architectural_type": {"type_name": tn[0][0] if tn else "", "sub_type": st[0][0] if st else ""},
            "architectural_style": {"style_name": sn[0][0] if sn else "", "sub_style": ss[0][0] if ss else ""},
            "visual_features": [{"visual_elements": elems[i][0] if i < len(elems) else "", "specific_feature": feats[i][0] if i < len(feats) else ""} for i in range(n)]
        }
    elif entity_type == "artifacts":
        tn = stats.get("artifacts_type_name", Counter()).most_common(1)
        st = stats.get("artifacts_type_sub", Counter()).most_common(1)
        elems = stats.get("visual_features_elem", Counter()).most_common(5)
        feats = stats.get("visual_features_feat", Counter()).most_common(5)
        n = max(len(elems), len(feats), 5)
        return {
            "artifacts_type": {"type_name": tn[0][0] if tn else "", "sub_type": st[0][0] if st else ""},
            "visual_features": [{"visual_elements": elems[i][0] if i < len(elems) else "", "specific_feature": feats[i][0] if i < len(feats) else ""} for i in range(n)]
        }
    elif entity_type == "landscape":
        tn = stats.get("landscape_type_name", Counter()).most_common(1)
        st = stats.get("landscape_type_sub", Counter()).most_common(1)
        sn = stats.get("landscape_style_elem", Counter()).most_common(3)
        ss = stats.get("landscape_style_feat", Counter()).most_common(3)
        elems = stats.get("visual_features_elem", Counter()).most_common(5)
        feats = stats.get("visual_features_feat", Counter()).most_common(5)
        n_style = max(len(sn), len(ss), 3)
        n_vf = max(len(elems), len(feats), 5)
        return {
            "landscape_type": {"type_name": tn[0][0] if tn else "", "sub_type": st[0][0] if st else ""},
            "landscape_style": [{"style_name": sn[i][0] if i < len(sn) else "", "sub_style": ss[i][0] if i < len(ss) else ""} for i in range(n_style)],
            "visual_features": [{"visual_elements": elems[i][0] if i < len(elems) else "", "specific_feature": feats[i][0] if i < len(feats) else ""} for i in range(n_vf)]
        }
    return {}


def main():
    print(f'\n[1] 读测试集: {TEST_PATH}')
    test_samples = []
    with open(TEST_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            test_samples.append(json.loads(line))
    print(f'  total: {len(test_samples)}')

    t1_samples = [s for s in test_samples if 'passage' in s]
    t2_samples = [s for s in test_samples if 'passage' not in s]
    print(f'  任务一(passage): {len(t1_samples)}')
    print(f'  任务二(image): {len(t2_samples)}')
    type_count = Counter(s.get('type', 'unknown') for s in t2_samples)
    print(f'  任务二 type分布: {dict(type_count)}')

    # ========== 任务一: LLM (或用cache) ==========
    print(f'\n[2] 任务一 LLM ({LLM_MODEL}) ...')
    t1_results = {}
    skipped_cache = 0
    for i, s in enumerate(t1_samples):
        pid = s['id']
        passage = s['passage']
        cache_file = os.path.join(CACHE_DIR, f"{pid}.json")

        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                # 验证是任务一格式 (有 entities 字段)
                if 'entities' in data:
                    skipped_cache += 1
                else:
                    data = None
            except:
                data = None
        else:
            data = None

        if data is None:
            prompt = T1_PROMPT.format(passage=passage[:1500])
            t0 = time.time()
            resp = call_llm_ollama(prompt) or ""
            elapsed = time.time() - t0
            raw = parse_json(resp)
            ents, rels = dedup_llm_result(raw)
            data = {"entities": ents, "relations": rels}
            try:
                with open(cache_file, 'w', encoding='utf-8') as f:
                    json.dump(data, f, ensure_ascii=False)
            except Exception as e:
                print(f"  [{pid}] cache write err: {e}", flush=True)
            print(f'  [{pid}] LLM={elapsed:.1f}s ents={len(data["entities"])} rels={len(data["relations"])}', flush=True)

        t1_results[pid] = {
            "id": pid,
            "entities": data.get("entities", []) or [],
            "relations": data.get("relations", []) or [],
            "target_attrs": {}
        }

    print(f'  任务一完成: cache {skipped_cache} 条 + 新生成 {len(t1_samples) - skipped_cache} 条', flush=True)

    # ========== 任务二: VL ==========
    print(f'\n[3] 任务二 VL (Qwen2.5-VL-3B) ...')
    type_stats = load_type_stats()
    t2_results = {}
    total_t2 = len(t2_samples)
    for i, s in enumerate(t2_samples):
        pid = s['id']
        et = s.get('type', '')
        mp = s.get('media_paths', '')
        url = mp if isinstance(mp, str) else (mp[0] if mp else '')
        if not url:
            url = ''

        cache_file = os.path.join(CACHE_DIR, f"{pid}.json")
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    attrs = json.load(f)
                # 任务二格式 (有 target_attrs 或 visual_features 等)
                if not isinstance(attrs, dict) or 'entities' in attrs:
                    attrs = {}
            except:
                attrs = {}
        else:
            attrs = {}

        if not attrs:
            if url and et in T2_PROMPTS:
                t0 = time.time()
                attrs = call_vl(url, et)
                elapsed = time.time() - t0
                print(f'  [{pid}] type={et} VL={elapsed:.1f}s ok={bool(attrs)}', flush=True)
                try:
                    with open(cache_file, 'w', encoding='utf-8') as f:
                        json.dump(attrs, f, ensure_ascii=False)
                except Exception as e:
                    print(f"  [{pid}] cache write err: {e}", flush=True)

        if not attrs:
            attrs = template_fallback(et, type_stats)

        t2_results[pid] = {
            "id": pid,
            "entities": [],
            "relations": [],
            "target_attrs": attrs
        }
        if (i + 1) % 20 == 0:
            print(f'  Progress: {i+1}/{total_t2}', flush=True)

    # ========== 合并输出 ==========
    print(f'\n[4] 合并输出: {OUTPUT_CSV}')
    all_results = []
    with open(TEST_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            s = json.loads(line)
            pid = s['id']
            if pid in t1_results:
                all_results.append(t1_results[pid])
            elif pid in t2_results:
                all_results.append(t2_results[pid])
            else:
                all_results.append({"id": pid, "entities": [], "relations": [], "target_attrs": {}})

    with open(OUTPUT_CSV, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(['id', 'entities', 'relations', 'target_attrs'])
        for r in all_results:
            writer.writerow([
                r['id'],
                json.dumps(r['entities'], ensure_ascii=False),
                json.dumps(r['relations'], ensure_ascii=False),
                json.dumps(r['target_attrs'], ensure_ascii=False) if r['target_attrs'] else ''
            ])

    with open(OUTPUT_JSONL, 'w', encoding='utf-8') as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    print(f'\n完成: {OUTPUT_CSV}', flush=True)
    print(f'  任务一: {len(t1_results)} 条', flush=True)
    print(f'  任务二: {len(t2_results)} 条', flush=True)
    nonempty = sum(1 for r in t2_results.values() if r['target_attrs'])
    print(f'  子任务二有内容: {nonempty}/{total_t2}', flush=True)


if __name__ == '__main__':
    main()

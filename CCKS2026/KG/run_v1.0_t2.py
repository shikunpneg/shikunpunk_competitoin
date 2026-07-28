"""v1.0 阶段2: 只跑子任务二 (用Qwen2.5-VL-3B本地推理)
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

print('=' * 60)
print(f'CCKS 2026 B榜 v{VERSION} - 阶段2: VL', flush=True)
print('=' * 60)

print('加载 Qwen2.5-VL-3B ...', flush=True)
processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
print('模型加载完成! 设备:', model.device, flush=True)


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
            # 减小图片到 448 加速
            max_size = 448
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
                    max_new_tokens=800,  # 减少tokens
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
    print(f'\n[1] 读测试集', flush=True)
    test_samples = []
    with open(TEST_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            test_samples.append(json.loads(line))
    t2_samples = [s for s in test_samples if 'passage' not in s]
    print(f'  task2 samples: {len(t2_samples)}', flush=True)
    type_count = Counter(s.get('type', 'unknown') for s in t2_samples)
    print(f'  types: {dict(type_count)}', flush=True)

    print(f'\n[2] 加载训练集模板', flush=True)
    type_stats = load_type_stats()

    print(f'\n[3] 处理子任务二', flush=True)
    t2_results = {}
    total_t2 = len(t2_samples)
    for i, s in enumerate(t2_samples):
        pid = s['id']
        et = s.get('type', '')
        mp = s.get('media_paths', '')
        url = mp if isinstance(mp, str) else (mp[0] if mp else '')
        if not url: url = ''

        cache_file = os.path.join(CACHE_DIR, f"{pid}.json")
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    attrs = json.load(f)
                if not isinstance(attrs, dict) or 'entities' in attrs:
                    attrs = {}
            except: attrs = {}
        else:
            attrs = {}

        if not attrs:
            if url and et in T2_PROMPTS:
                t0 = time.time()
                attrs = call_vl(url, et)
                elapsed = time.time() - t0
                print(f'  [{i+1}/{total_t2}] {pid} type={et} VL={elapsed:.1f}s ok={bool(attrs)}', flush=True)
                with open(cache_file, 'w', encoding='utf-8') as f:
                    json.dump(attrs, f, ensure_ascii=False)

        if not attrs:
            attrs = template_fallback(et, type_stats)

        t2_results[pid] = {
            "id": pid,
            "entities": [],
            "relations": [],
            "target_attrs": attrs
        }

    # 合并
    print(f'\n[4] 合并输出: {OUTPUT_CSV}', flush=True)
    t1_results = {}
    with open(CACHE_DIR, 'r=skip', encoding='utf-8') if False else open(CACHE_DIR, 'r', encoding='utf-8') as f:
        pass  # not used
    # 直接从测试集+cache重建
    t1_results = {}
    for s in test_samples:
        if 'passage' not in s: continue
        pid = s['id']
        cache_file = os.path.join(CACHE_DIR, f"{pid}.json")
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                if 'entities' in data:
                    t1_results[pid] = {
                        "id": pid,
                        "entities": data.get("entities", []),
                        "relations": data.get("relations", []),
                        "target_attrs": {}
                    }
            except: pass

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


if __name__ == '__main__':
    main()

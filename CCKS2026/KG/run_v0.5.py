"""v0.5: 用本地Qwen2.5-VL-3B直接处理子任务二
读取v0.2的子任务一结果 + VL直接输出中文JSON target_attrs
"""
import json
import os
import re
import csv
import time
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from PIL import Image
import requests
from io import BytesIO
from collections import Counter, defaultdict

VERSION = "v0.5"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(BASE_DIR, "dataset", "train.jsonl")
TEST_PATH = os.path.join(BASE_DIR, "dataset", "test_a.jsonl")
OUTPUT_CSV = os.path.join(BASE_DIR, "dataset", f"submit_{VERSION}.csv")
OUTPUT_JSONL = os.path.join(BASE_DIR, "dataset", f"submit_{VERSION}.jsonl")
V0_2_CSV = os.path.join(BASE_DIR, "dataset", "submit_v0.2.csv")
MODEL_PATH = "E:/models/Qwen2.5-VL-3B-Instruct"
CACHE_DIR = os.path.join(BASE_DIR, "cache_v05")
os.makedirs(CACHE_DIR, exist_ok=True)


# 加载模型
print('=' * 60)
print('加载 Qwen2.5-VL-3B-Instruct ...')
print('=' * 60)

processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
print('模型加载完成! 设备:', model.device)


# Prompt模板
PROMPTS = {
    "architectural_spot": """请仔细观察这张中国建筑图片。识别建筑类型、风格和视觉特征。

请严格按以下JSON格式输出（仅输出JSON，不要任何其他说明文字）：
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
    {"visual_elements": "视觉类别(中文，如: 屋顶形式/色彩氛围/墙体与立面/结构与构架/屋面材质/彩绘装饰/院落与空间)", "specific_feature": "具体特征(中文，3-15字，如: 歇山顶/灰瓦/白墙/飞檐/雕梁画栋/小青瓦/彩画)"},
    ...至少5条
  ]
}

要求：
1. 严格按JSON格式输出
2. visual_features至少5-7条
3. 不知道的字段填空字符串""，不要编造
4. 用中文输出""",

    "artifacts": """请仔细观察这张中国文物图片。识别文物类别和视觉特征。

请严格按以下JSON格式输出（仅输出JSON，不要任何其他说明文字）：
{
  "artifacts_type": {
    "type_name": "文物类别(中文，从以下选: 陶瓷器/文房用具/书画/雕塑造像/金属器/漆器/家具/玉石器)",
    "sub_type": "具体子类型(中文，如: 唐三彩/青花瓷/印泥盒/绘画/金铜佛造像/画像石/玉璧/铜镜)"
  },
  "visual_features": [
    {"visual_elements": "视觉类别(中文，如: 表面工艺/功能器型/材质质感/颜色主调/纹饰主题/造型轮廓/装饰细节)", "specific_feature": "具体特征(中文，如: 彩绘/模铸/瓷光/墨黑/花鸟鱼虫/圆形/雕刻)"},
    ...至少5条
  ]
}

要求：
1. 严格按JSON格式输出
2. visual_features至少5-7条
3. 不知道的字段填空字符串""
4. 用中文输出""",

    "landscape": """请仔细观察这张自然景观图片。识别景观类型、风格和视觉特征。

请严格按以下JSON格式输出（仅输出JSON，不要任何其他说明文字）：
{
  "landscape_type": {
    "type_name": "景观大类(中文，从以下选: 地质奇观/水域风光/天象季相景观/生态景观/名山胜岳)",
    "sub_type": "具体子类型(中文，如: 溶洞景区/观光游憩河段/沙漠景区/湖泊景区/草原景区/雪山/峡谷)"
  },
  "landscape_style": [
    {"style_name": "景观维度(中文，如: 地貌成因/景观气质/地域自然带)", "sub_style": "具体风格(中文，如: 喀斯特地貌/瑰丽奇幻/亚热带山水/秀丽婉约)"},
    ...至少2条
  ],
  "visual_features": [
    {"visual_elements": "视觉类别(中文，如: 地貌形态/地表基质/植被类型/主色调/空间层次/水体形态/天空状态)", "specific_feature": "具体特征(中文，如: 喀斯特石柱/蓝色系/远景层次/山+水/云海)"},
    ...至少5条
  ]
}

要求：
1. 严格按JSON格式输出
2. landscape_style至少2-3条
3. visual_features至少5-7条
4. 不知道的字段填空字符串""
5. 用中文输出"""
}


def call_vl(image_url, entity_type, retry=2):
    """调用Qwen2.5-VL处理图片"""
    if entity_type not in PROMPTS:
        return {}
    prompt = PROMPTS[entity_type]

    for attempt in range(retry):
        try:
            # 下载图片
            r = requests.get(image_url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code != 200:
                continue
            image = Image.open(BytesIO(r.content)).convert("RGB")

            # 构造消息
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt}
                    ]
                }
            ]

            # 推理
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to(model.device)

            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=1500,
                    do_sample=False,
                    temperature=1.0
                )

            generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
            output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True)[0]

            # 解析
            return parse_json(output_text)

        except Exception as e:
            print(f"  [VL err] {e}, retry {attempt+1}", flush=True)
            time.sleep(2)
    return {}


def parse_json(response):
    response = response.strip()
    try:
        return json.loads(response)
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


def load_type_stats():
    type_stats = defaultdict(lambda: defaultdict(Counter))
    with open(TRAIN_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            s = json.loads(line)
            if 'passage' in s: continue
            t = s['type']
            ta = s['target_attrs']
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


def process_task2(samples, type_stats):
    results = []
    total = len(samples)
    print(f'\n[Task2 v0.5] 处理 {total} 条 (Qwen2.5-VL-3B)', flush=True)

    for i, s in enumerate(samples):
        pid = s['id']
        et = s.get('type', '')
        mp = s.get('media_paths', '')
        url = mp if isinstance(mp, str) else (mp[0] if mp else '')
        if not url:
            url = ''

        cache_file = os.path.join(CACHE_DIR, f"{pid}.json")
        if os.path.exists(cache_file):
            with open(cache_file, 'r', encoding='utf-8') as f:
                attrs = json.load(f)
        else:
            attrs = {}
            if url and et in PROMPTS:
                t0 = time.time()
                attrs = call_vl(url, et)
                elapsed = time.time() - t0
                has = bool(attrs)
                print(f'  [{pid}] VL={elapsed:.1f}s ok={has}', flush=True)
                with open(cache_file, 'w', encoding='utf-8') as f:
                    json.dump(attrs, f, ensure_ascii=False)

        if not attrs:
            attrs = template_fallback(et, type_stats)

        results.append({'id': pid, 'entities': [], 'relations': [], 'target_attrs': attrs})

        if (i + 1) % 10 == 0:
            print(f'  Progress: {i+1}/{total}', flush=True)

    return results


def main():
    print(f'\n[1] 读v0.2结果: {V0_2_CSV}')
    v2_results = {}
    with open(V0_2_CSV, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            v2_results[r['id']] = r
    print(f'  loaded: {len(v2_results)}')

    print(f'\n[2] 读测试集子任务二')
    t2_samples = []
    with open(TEST_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            s = json.loads(line)
            if 'passage' not in s:
                t2_samples.append(s)
    print(f'  task2: {len(t2_samples)}')

    type_stats = load_type_stats()

    t2_results = process_task2(t2_samples, type_stats)

    all_results = []
    with open(TEST_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            s = json.loads(line)
            pid = s['id']
            if pid in v2_results:
                r = v2_results[pid]
                all_results.append({
                    'id': pid,
                    'entities': json.loads(r['entities']),
                    'relations': json.loads(r['relations']),
                    'target_attrs': json.loads(r['target_attrs']) if r['target_attrs'] else {}
                })
            else:
                all_results.append({'id': pid, 'entities': [], 'relations': [], 'target_attrs': {}})

    t2_map = {r['id']: r for r in t2_results}
    for r in all_results:
        if r['id'] in t2_map:
            r['target_attrs'] = t2_map[r['id']]['target_attrs']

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

    nonempty = sum(1 for r in all_results if r['target_attrs'])
    print(f'子任务二有内容: {nonempty}/200', flush=True)


if __name__ == '__main__':
    main()

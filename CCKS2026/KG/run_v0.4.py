"""v0.4: 子任务二 - moondream英文看图 + qwen2.5中文JSON输出
读取v0.2的子任务一结果，合并输出v0.4
"""
import json
import os
import re
import csv
import time
import requests
import base64
from collections import Counter, defaultdict

VERSION = "v0.4"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(BASE_DIR, "dataset", "train.jsonl")
TEST_PATH = os.path.join(BASE_DIR, "dataset", "test_a.jsonl")
OUTPUT_CSV = os.path.join(BASE_DIR, "dataset", f"submit_{VERSION}.csv")
OUTPUT_JSONL = os.path.join(BASE_DIR, "dataset", f"submit_{VERSION}.jsonl")
V0_2_CSV = os.path.join(BASE_DIR, "dataset", "submit_v0.2.csv")
CACHE_DIR = os.path.join(BASE_DIR, "cache_v04")
os.makedirs(CACHE_DIR, exist_ok=True)

OLLAMA_URL = "http://localhost:11434/api/generate"
VL_MODEL = "moondream"
LLM_MODEL = "qwen2.5:7b"
TIMEOUT = 180


def call_vl_en(img_url, entity_type, retry=2):
    """英文prompt调用moondream获取图片描述"""
    en_prompts = {
        "architectural_spot": "Describe this Chinese building briefly. Mention the architectural type, style, colors, structural features, and decorations.",
        "artifacts": "Describe this Chinese cultural artifact briefly. Mention what type of artifact it is, its color, material, shape, decoration, and pattern.",
        "landscape": "Describe this natural landscape briefly. Mention the landform type, dominant features, colors, vegetation, water bodies, and sky."
    }
    prompt = en_prompts.get(entity_type, "Describe this image in detail.")

    for attempt in range(retry):
        try:
            r = requests.get(img_url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code != 200:
                return ""
            img_b64 = base64.b64encode(r.content).decode('utf-8')
        except Exception as e:
            print(f"  [img dl err] {e}", flush=True)
            time.sleep(1)
            continue

        try:
            r = requests.post(
                OLLAMA_URL,
                json={
                    'model': VL_MODEL,
                    'prompt': prompt,
                    'images': [img_b64],
                    'stream': False,
                    'options': {'temperature': 0.1, 'num_predict': 400}
                },
                timeout=TIMEOUT
            )
            if r.status_code == 200:
                return r.json().get('response', '')
        except Exception as e:
            print(f"  [VL err] {e}", flush=True)
            time.sleep(2)
    return ""


def call_llm_json(en_desc, entity_type, retry=2):
    """英文描述 + type → qwen2.5输出中文target_attrs JSON"""
    templates = {
        "architectural_spot": """请根据以下图片描述，输出严格的JSON格式（仅输出JSON，不要其他文字）：

图片描述（英文）：{desc}

JSON格式：
{{
  "architectural_type": {{
    "type_name": "建筑类型(中文，从以下选择: 民居建筑/园林建筑/宫殿衙署/宗教建筑/祭祀坛庙/纪念性建筑/近现代建筑)",
    "sub_type": "具体子类型(中文，如: 皇家宫殿/私家园林/土楼围屋/民间祠堂/四合院/纪念性建筑/庙宇/塔)"
  }},
  "architectural_style": {{
    "style_name": "建筑风格(中文，从以下选择: 徽派建筑/晋派建筑/江南园林/藏式建筑/闽派建筑/岭南建筑/川西民居/客家建筑/明清官式/现代建筑)",
    "sub_style": "风格子类型(中文，可空)"
  }},
  "visual_features": [
    {{"visual_elements": "视觉类别(中文，如: 屋顶形式/色彩氛围/墙体与立面/结构与构架/屋面材质/彩绘装饰/院落与空间)", "specific_feature": "具体特征(中文，如: 歇山顶/灰瓦/白墙/飞檐/雕梁画栋)"}},
    ...至少5条
  ]
}}""",
        "artifacts": """请根据以下图片描述，输出严格的JSON格式（仅输出JSON，不要其他文字）：

图片描述（英文）：{desc}

JSON格式：
{{
  "artifacts_type": {{
    "type_name": "文物类别(中文，从以下选择: 陶瓷器/文房用具/书画/雕塑造像/金属器/漆器/家具/玉石器)",
    "sub_type": "具体子类型(中文，如: 唐三彩/青花瓷/印泥盒/绘画/金铜佛造像/画像石)"
  }},
  "visual_features": [
    {{"visual_elements": "视觉类别(中文，如: 表面工艺/功能器型/材质质感/颜色主调/纹饰主题/造型轮廓/装饰细节)", "specific_feature": "具体特征(中文，如: 彩绘/模铸/瓷光/墨黑/花鸟鱼虫)"}},
    ...至少5条
  ]
}}""",
        "landscape": """请根据以下图片描述，输出严格的JSON格式（仅输出JSON，不要其他文字）：

图片描述（英文）：{desc}

JSON格式：
{{
  "landscape_type": {{
    "type_name": "景观大类(中文，从以下选择: 地质奇观/水域风光/天象季相景观/生态景观/名山胜岳)",
    "sub_type": "具体子类型(中文，如: 溶洞景区/观光游憩河段/沙漠景区/湖泊景区/草原景区)"
  }},
  "landscape_style": [
    {{"style_name": "景观维度(中文，如: 地貌成因/景观气质/地域自然带)", "sub_style": "具体风格(中文，如: 喀斯特地貌/瑰丽奇幻/亚热带山水/秀丽婉约)"}},
    ...至少2条
  ],
  "visual_features": [
    {{"visual_elements": "视觉类别(中文，如: 地貌形态/地表基质/植被类型/主色调/空间层次/水体形态/天空状态)", "specific_feature": "具体特征(中文，如: 喀斯特石柱/蓝色系/远景层次/山+水)"}},
    ...至少5条
  ]
}}"""
    }

    template = templates.get(entity_type, "")
    if not template:
        return {}

    prompt = template.format(desc=en_desc)

    for attempt in range(retry):
        try:
            r = requests.post(
                OLLAMA_URL,
                json={
                    'model': LLM_MODEL,
                    'prompt': prompt,
                    'stream': False,
                    'options': {'temperature': 0.1, 'num_predict': 1500}
                },
                timeout=TIMEOUT
            )
            if r.status_code == 200:
                return r.json().get('response', '')
        except Exception as e:
            print(f"  [LLM err] {e}", flush=True)
            time.sleep(2)
    return ""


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
            "visual_features": [
                {"visual_elements": elems[i][0] if i < len(elems) else "",
                 "specific_feature": feats[i][0] if i < len(feats) else ""}
                for i in range(n)
            ]
        }
    elif entity_type == "artifacts":
        tn = stats.get("artifacts_type_name", Counter()).most_common(1)
        st = stats.get("artifacts_type_sub", Counter()).most_common(1)
        elems = stats.get("visual_features_elem", Counter()).most_common(5)
        feats = stats.get("visual_features_feat", Counter()).most_common(5)
        n = max(len(elems), len(feats), 5)
        return {
            "artifacts_type": {"type_name": tn[0][0] if tn else "", "sub_type": st[0][0] if st else ""},
            "visual_features": [
                {"visual_elements": elems[i][0] if i < len(elems) else "",
                 "specific_feature": feats[i][0] if i < len(feats) else ""}
                for i in range(n)
            ]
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
            "landscape_style": [
                {"style_name": sn[i][0] if i < len(sn) else "",
                 "sub_style": ss[i][0] if i < len(ss) else ""}
                for i in range(n_style)
            ],
            "visual_features": [
                {"visual_elements": elems[i][0] if i < len(elems) else "",
                 "specific_feature": feats[i][0] if i < len(feats) else ""}
                for i in range(n_vf)
            ]
        }
    return {}


def process_task2(samples, type_stats):
    results = []
    total = len(samples)
    print(f'\n[Task2 v0.4] 处理 {total} 条', flush=True)
    print('  阶段1: moondream英文看图', flush=True)
    print('  阶段2: qwen2.5中文化结构化', flush=True)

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
            if url and et:
                # 阶段1: 英文看图
                t0 = time.time()
                en_desc = call_vl_en(url, et)
                t_vl = time.time() - t0

                # 阶段2: 中文结构化
                t1 = time.time()
                if en_desc:
                    llm_resp = call_llm_json(en_desc, et)
                    attrs = parse_json(llm_resp)
                t_llm = time.time() - t1

                has_attrs = bool(attrs)
                print(f'  [{pid}] VL={t_vl:.1f}s LLM={t_llm:.1f}s ok={has_attrs}', flush=True)

                with open(cache_file, 'w', encoding='utf-8') as f:
                    json.dump(attrs, f, ensure_ascii=False)

        if not attrs:
            attrs = template_fallback(et, type_stats)

        results.append({'id': pid, 'entities': [], 'relations': [], 'target_attrs': attrs})

        if (i + 1) % 20 == 0:
            print(f'  Progress: {i+1}/{total}', flush=True)

    return results


def main():
    print('=' * 60)
    print(f'CCKS 2026 v0.4 - 两阶段VL')
    print('=' * 60)

    print(f'\n[1] 读v0.2结果', flush=True)
    v2_results = {}
    with open(V0_2_CSV, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            v2_results[r['id']] = r
    print(f'  loaded: {len(v2_results)}', flush=True)

    print(f'\n[2] 读测试集子任务二', flush=True)
    t2_samples = []
    with open(TEST_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            s = json.loads(line)
            if 'passage' not in s:
                t2_samples.append(s)
    print(f'  task2: {len(t2_samples)}', flush=True)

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

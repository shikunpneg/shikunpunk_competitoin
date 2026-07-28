"""v0.3: 只重跑子任务二 (用moondream VL)
读取v0.2的子任务一结果，合并后输出v0.3
"""
import json
import os
import re
import csv
import time
import requests
import base64
from collections import Counter, defaultdict

# 配置
VERSION = "v0.3"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(BASE_DIR, "dataset", "train.jsonl")
TEST_PATH = os.path.join(BASE_DIR, "dataset", "test_a.jsonl")
OUTPUT_CSV = os.path.join(BASE_DIR, "dataset", f"submit_{VERSION}.csv")
OUTPUT_JSONL = os.path.join(BASE_DIR, "dataset", f"submit_{VERSION}.jsonl")
V0_2_CSV = os.path.join(BASE_DIR, "dataset", "submit_v0.2.csv")
CACHE_DIR = os.path.join(BASE_DIR, "cache_vl")
os.makedirs(CACHE_DIR, exist_ok=True)

OLLAMA_URL = "http://localhost:11434/api/generate"
VL_MODEL = "moondream"
TIMEOUT = 60


def call_vl(img_url, prompt, retry=2):
    """调用moondream VL模型"""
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
                    'options': {'temperature': 0.1, 'num_predict': 800}
                },
                timeout=TIMEOUT
            )
            if r.status_code == 200:
                return r.json().get('response', '')
        except Exception as e:
            print(f"  [VL err] {e}", flush=True)
            time.sleep(2)
    return ""


# 英文prompt: moondream英文能力好
PROMPTS = {
    "architectural_spot": """Look at this Chinese cultural heritage building. Identify the architectural type, style, and visual features.

Output in this strict JSON format (only JSON, no other text):
{
  "architectural_type": {
    "type_name": "type in Chinese (e.g. 民居建筑, 园林建筑, 宫殿衙署, 宗教建筑, 祭祀坛庙, 近现代建筑)",
    "sub_type": "sub-type in Chinese (e.g. 皇家宫殿, 私家园林, 土楼围屋, 民间祠堂, 四合院, 纪念性建筑)"
  },
  "architectural_style": {
    "style_name": "style in Chinese (e.g. 徽派建筑, 晋派建筑, 江南园林, 藏式建筑, 闽派建筑, 岭南建筑, 川西民居)",
    "sub_style": "sub-style in Chinese (e.g. 明清官式建筑, 苏扬园林, 客家建筑, 吊脚楼)"
  },
  "visual_features": [
    {"visual_elements": "feature category in Chinese (e.g. 屋顶形式, 色彩氛围, 墙体与立面, 结构与构架, 屋面材质, 彩绘装饰, 院落与空间)", "specific_feature": "actual feature in Chinese (e.g. 歇山顶, 灰瓦, 白墙黛瓦, 飞檐, 雕梁画栋)"},
    ...at least 5 entries
  ]
}

IMPORTANT: Output in Chinese characters, use empty string "" for unknown fields.""",

    "artifacts": """Look at this Chinese cultural artifact. Identify the type and visual features.

Output in this strict JSON format (only JSON, no other text):
{
  "artifacts_type": {
    "type_name": "type in Chinese (e.g. 陶瓷器, 文房用具, 书画, 雕塑造像, 金属器, 漆器, 家具)",
    "sub_type": "sub-type in Chinese (e.g. 唐三彩, 青花瓷, 印泥盒, 绘画, 金铜佛造像, 画像石)"
  },
  "visual_features": [
    {"visual_elements": "feature category in Chinese (e.g. 表面工艺, 功能器型, 材质质感, 颜色主调, 纹饰主题, 造型轮廓, 装饰细节)", "specific_feature": "actual feature in Chinese (e.g. 彩绘, 模铸, 瓷光, 墨黑, 花鸟鱼虫)"},
    ...at least 5 entries
  ]
}

IMPORTANT: Output in Chinese characters, use empty string "" for unknown fields.""",

    "landscape": """Look at this natural landscape photo. Identify the type, style, and visual features.

Output in this strict JSON format (only JSON, no other text):
{
  "landscape_type": {
    "type_name": "landscape category in Chinese (e.g. 地质奇观, 水域风光, 天象季相景观, 生态景观, 名山胜岳)",
    "sub_type": "sub-type in Chinese (e.g. 溶洞景区, 观光游憩河段, 沙漠景区, 湖泊景区)"
  },
  "landscape_style": [
    {"style_name": "style dimension in Chinese (e.g. 地貌成因, 景观气质, 地域自然带)", "sub_style": "actual style in Chinese (e.g. 喀斯特地貌, 瑰丽奇幻, 亚热带山水, 秀丽婉约)"},
    ...at least 2 entries
  ],
  "visual_features": [
    {"visual_elements": "feature category in Chinese (e.g. 地貌形态, 地表基质, 植被类型, 主色调, 空间层次, 水体形态, 天空状态)", "specific_feature": "actual feature in Chinese (e.g. 喀斯特石柱, 蓝色系, 远景层次, 山+水)"},
    ...at least 5 entries
  ]
}

IMPORTANT: Output in Chinese characters, use empty string "" for unknown fields."""
}


# 训练集众数模板 (作为fallback)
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
    """众数模板 (v0.2方案)"""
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


def parse_vl_json(response):
    """解析VL输出"""
    response = response.strip()
    # 找JSON块
    m = re.search(r'\{.*\}', response, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except:
            pass
    return {}


def process_task2_vl(samples, type_stats):
    """用VL模型处理子任务二"""
    results = []
    total = len(samples)
    print(f'\n[Task2-VL] 处理 {total} 条, 模型={VL_MODEL}', flush=True)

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
                prompt = PROMPTS[et]
                t0 = time.time()
                resp = call_vl(url, prompt)
                elapsed = time.time() - t0
                attrs = parse_vl_json(resp)
                if attrs:
                    print(f'  [{pid}] VL ok ({elapsed:.1f}s) keys={list(attrs.keys())}', flush=True)
                else:
                    print(f'  [{pid}] VL empty ({elapsed:.1f}s)', flush=True)
                with open(cache_file, 'w', encoding='utf-8') as f:
                    json.dump(attrs, f, ensure_ascii=False)

        # fallback
        if not attrs:
            attrs = template_fallback(et, type_stats)

        results.append({'id': pid, 'entities': [], 'relations': [], 'target_attrs': attrs})

        if (i + 1) % 20 == 0:
            print(f'  Progress: {i+1}/{total}', flush=True)

    return results


def main():
    print('=' * 60)
    print(f'CCKS 2026 v0.3 - 仅VL子任务二')
    print('=' * 60)

    # 读v0.2的子任务一结果
    print(f'\n[1] 读v0.2结果: {V0_2_CSV}', flush=True)
    v2_results = {}
    with open(V0_2_CSV, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            v2_results[r['id']] = r
    print(f'  loaded: {len(v2_results)}', flush=True)

    # 读测试集子任务二样本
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

    # 加载模板
    type_stats = load_type_stats()

    # VL处理子任务二
    t2_results = process_task2_vl(t2_samples, type_stats)

    # 合并: 子任务一用v0.2, 子任务二用v0.3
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

    # 替换子任务二结果
    t2_map = {r['id']: r for r in t2_results}
    for r in all_results:
        if r['id'] in t2_map:
            r['target_attrs'] = t2_map[r['id']]['target_attrs']

    # 写入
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
    print(f'JSONL: {OUTPUT_JSONL}', flush=True)

    # 统计
    nonempty = sum(1 for r in all_results if r['target_attrs'])
    print(f'子任务二有内容: {nonempty}/200', flush=True)


if __name__ == '__main__':
    main()

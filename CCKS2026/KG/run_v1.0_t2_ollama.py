"""v1.0 B榜 阶段2-子任务二: 用Ollama qwen2.5:7b + 训练集few-shot生成target_attrs

速度: ~15秒/条，200条约50分钟
策略:
  1. 已有cache直接复用
  2. 调Ollama生成结构化JSON
  3. 解析失败则用模板回退
  4. 最终合并任务一+任务二，生成CSV+JSONL
"""
import json
import os
import re
import csv
import time
import requests

VERSION = "v1.0"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(BASE_DIR, "dataset-b", "dataset", "train.jsonl")
TEST_PATH = os.path.join(BASE_DIR, "dataset-b", "dataset", "test_b.jsonl")
EX_PATH = os.path.join(BASE_DIR, "dataset-b", "dataset", "fewshot_examples.json")
OUTPUT_CSV = os.path.join(BASE_DIR, "dataset-b", "dataset", f"submit_{VERSION}.csv")
OUTPUT_JSONL = os.path.join(BASE_DIR, "dataset-b", "dataset", f"submit_{VERSION}.jsonl")
CACHE_DIR = os.path.join(BASE_DIR, "cache_b_v10")
os.makedirs(CACHE_DIR, exist_ok=True)

OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "qwen2.5:7b"
TIMEOUT = 60

print('=' * 60, flush=True)
print(f'CCKS 2026 B榜 v{VERSION} - 阶段2: Ollama生成target_attrs', flush=True)
print('=' * 60, flush=True)


def load_fewshot():
    with open(EX_PATH, 'r', encoding='utf-8') as f:
        ex = json.load(f)
    out = {}
    for t, lst in ex.items():
        out[t] = [json.dumps(s.get('target_attrs', {}), ensure_ascii=False) for s in lst]
    return out


FEWSHOT = load_fewshot()


def build_prompt(entity_type, sample_id):
    examples = FEWSHOT.get(entity_type, [])
    ex_text = "\n\n".join([f"【示例{i+1} - {entity_type}】\n{e}" for i, e in enumerate(examples)])

    if entity_type == "architectural_spot":
        schema_hint = '''输出格式（仅JSON，不要任何解释）:
{"architectural_type": {"type_name": "建筑类型(从以下选: 民居建筑/园林建筑/宫殿衙署/宗教建筑/祭祀坛庙/纪念性建筑/近现代建筑)", "sub_type": "具体子类型"}, "architectural_style": {"style_name": "建筑风格(从以下选: 徽派建筑/晋派建筑/江南园林/藏式建筑/闽派建筑/岭南建筑/川西民居/客家建筑/明清官式/现代建筑)", "sub_style": "风格子类型"}, "visual_features": [{"visual_elements": "视觉类别", "specific_feature": "具体特征"}, ...至少5条]}'''
    elif entity_type == "artifacts":
        schema_hint = '''输出格式（仅JSON，不要任何解释）:
{"artifacts_type": {"type_name": "文物类别(从以下选: 陶瓷器/文房用具/书画/雕塑造像/金属器/漆器/家具/玉石器)", "sub_type": "具体子类型"}, "visual_features": [{"visual_elements": "视觉类别", "specific_feature": "具体特征"}, ...至少5条]}'''
    elif entity_type == "landscape":
        schema_hint = '''输出格式（仅JSON，不要任何解释）:
{"landscape_type": {"type_name": "景观大类(从以下选: 地质奇观/水域风光/天象季相景观/生态景观/名山胜岳)", "sub_type": "具体子类型"}, "landscape_style": [{"style_name": "景观维度", "sub_style": "具体风格"}, ...至少2条], "visual_features": [{"visual_elements": "视觉类别", "specific_feature": "具体特征"}, ...至少5条]}'''
    else:
        return ""

    prompt = f"""你是中国文旅知识图谱专家。根据图片类型，参考示例，生成符合schema的target_attrs JSON。

{ex_text}

【任务】类型={entity_type}，ID={sample_id}

{schema_hint}

只输出JSON："""
    return prompt


def call_llm(prompt, retry=2):
    for attempt in range(retry):
        try:
            r = requests.post(
                OLLAMA_URL,
                json={
                    "model": LLM_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.3, "num_predict": 1000, "top_p": 0.9}
                },
                timeout=TIMEOUT
            )
            if r.status_code == 200:
                resp = r.json().get("response", "") or ""
                return resp
        except Exception as e:
            print(f"  [LLM err] {e}, retry {attempt+1}", flush=True)
            time.sleep(2)
    return ""


def parse_json(response):
    if response is None:
        return {}
    response = response.strip()
    if not response:
        return {}
    # 去除 ```json``` 包裹
    response = re.sub(r'^```(?:json)?\s*', '', response)
    response = re.sub(r'\s*```\s*$', '', response)
    try:
        d = json.loads(response)
        if isinstance(d, dict):
            return d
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
    """从训练集统计最常见的type_name/sub_type等"""
    from collections import Counter, defaultdict
    type_stats = defaultdict(lambda: defaultdict(Counter))
    with open(TRAIN_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            s = json.loads(line)
            if 'passage' in s: continue
            t = s.get('type', '')
            ta = s.get('target_attrs', {})
            for k, v in ta.items():
                if isinstance(v, dict):
                    tn = v.get('type_name', '') or v.get('style_name', '')
                    st = v.get('sub_type', '') or v.get('sub_style', '')
                    if isinstance(tn, str) and tn: type_stats[t][k+'_name'].update([tn])
                    if isinstance(st, str) and st: type_stats[t][k+'_sub'].update([st])
                elif isinstance(v, list):
                    for it in v:
                        if isinstance(it, dict):
                            ve = it.get('visual_elements', '') or it.get('style_name', '')
                            sf = it.get('specific_feature', '') or it.get('sub_style', '')
                            if isinstance(ve, str) and ve: type_stats[t][k+'_elem'].update([ve])
                            if isinstance(sf, str) and sf: type_stats[t][k+'_feat'].update([sf])
    return type_stats


def template_fallback(entity_type, type_stats):
    """如果LLM失败，用训练集统计最常见值填充"""
    from collections import Counter
    stats = type_stats.get(entity_type, {})
    if entity_type == "architectural_spot":
        tn = stats.get("architectural_type_name", Counter()).most_common(1)
        st = stats.get("architectural_type_sub", Counter()).most_common(1)
        sn = stats.get("architectural_style_name", Counter()).most_common(1)
        ss = stats.get("architectural_style_sub", Counter()).most_common(1)
        elems = stats.get("visual_features_elem", Counter()).most_common(8)
        feats = stats.get("visual_features_feat", Counter()).most_common(8)
        n = max(len(elems), len(feats), 5)
        return {
            "architectural_type": {"type_name": tn[0][0] if tn else "民居建筑", "sub_type": st[0][0] if st else ""},
            "architectural_style": {"style_name": sn[0][0] if sn else "", "sub_style": ss[0][0] if ss else ""},
            "visual_features": [{"visual_elements": elems[i][0] if i < len(elems) else "", "specific_feature": feats[i][0] if i < len(feats) else ""} for i in range(n)]
        }
    elif entity_type == "artifacts":
        tn = stats.get("artifacts_type_name", Counter()).most_common(1)
        st = stats.get("artifacts_type_sub", Counter()).most_common(1)
        elems = stats.get("visual_features_elem", Counter()).most_common(8)
        feats = stats.get("visual_features_feat", Counter()).most_common(8)
        n = max(len(elems), len(feats), 5)
        return {
            "artifacts_type": {"type_name": tn[0][0] if tn else "陶瓷器", "sub_type": st[0][0] if st else ""},
            "visual_features": [{"visual_elements": elems[i][0] if i < len(elems) else "", "specific_feature": feats[i][0] if i < len(feats) else ""} for i in range(n)]
        }
    elif entity_type == "landscape":
        tn = stats.get("landscape_type_name", Counter()).most_common(1)
        st = stats.get("landscape_type_sub", Counter()).most_common(1)
        sn = stats.get("landscape_style_elem", Counter()).most_common(3)
        ss = stats.get("landscape_style_feat", Counter()).most_common(3)
        elems = stats.get("visual_features_elem", Counter()).most_common(8)
        feats = stats.get("visual_features_feat", Counter()).most_common(8)
        n_style = max(len(sn), len(ss), 2)
        n_vf = max(len(elems), len(feats), 5)
        return {
            "landscape_type": {"type_name": tn[0][0] if tn else "名山胜岳", "sub_type": st[0][0] if st else ""},
            "landscape_style": [{"style_name": sn[i][0] if i < len(sn) else "", "sub_style": ss[i][0] if i < len(ss) else ""} for i in range(n_style)],
            "visual_features": [{"visual_elements": elems[i][0] if i < len(elems) else "", "specific_feature": feats[i][0] if i < len(feats) else ""} for i in range(n_vf)]
        }
    return {}


def validate_attrs(attrs, entity_type):
    """校验生成的JSON是否符合schema，缺失字段则补默认"""
    if not isinstance(attrs, dict):
        return template_fallback(entity_type, type_stats)

    if entity_type == "architectural_spot":
        if "architectural_type" not in attrs or not isinstance(attrs["architectural_type"], dict):
            attrs["architectural_type"] = {"type_name": "民居建筑", "sub_type": ""}
        if "architectural_style" not in attrs or not isinstance(attrs["architectural_style"], dict):
            attrs["architectural_style"] = {"style_name": "", "sub_style": ""}
        if "visual_features" not in attrs or not isinstance(attrs["visual_features"], list) or len(attrs["visual_features"]) < 1:
            attrs["visual_features"] = [{"visual_elements": "", "specific_feature": ""}]
    elif entity_type == "artifacts":
        if "artifacts_type" not in attrs or not isinstance(attrs["artifacts_type"], dict):
            attrs["artifacts_type"] = {"type_name": "陶瓷器", "sub_type": ""}
        if "visual_features" not in attrs or not isinstance(attrs["visual_features"], list) or len(attrs["visual_features"]) < 1:
            attrs["visual_features"] = [{"visual_elements": "", "specific_feature": ""}]
    elif entity_type == "landscape":
        if "landscape_type" not in attrs or not isinstance(attrs["landscape_type"], dict):
            attrs["landscape_type"] = {"type_name": "名山胜岳", "sub_type": ""}
        if "landscape_style" not in attrs or not isinstance(attrs["landscape_style"], list) or len(attrs["landscape_style"]) < 1:
            attrs["landscape_style"] = [{"style_name": "", "sub_style": ""}]
        if "visual_features" not in attrs or not isinstance(attrs["visual_features"], list) or len(attrs["visual_features"]) < 1:
            attrs["visual_features"] = [{"visual_elements": "", "specific_feature": ""}]

    return attrs


type_stats = load_type_stats()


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

    from collections import Counter
    type_count = Counter(s.get('type', '?') for s in t2_samples)
    print(f'  type分布: {dict(type_count)}', flush=True)

    print(f'\n[2] 处理子任务二 (Ollama {LLM_MODEL}) ...', flush=True)
    t2_results = {}
    processed = 0
    skipped = 0
    failed = 0
    total = len(t2_samples)
    t_start = time.time()

    for i, s in enumerate(t2_samples):
        pid = s['id']
        et = s.get('type', '')

        cache_file = os.path.join(CACHE_DIR, f"{pid}.json")
        attrs = {}
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    cached = json.load(f)
                # 验证是任务二格式（没有entities字段，有type相关字段）
                if isinstance(cached, dict) and 'entities' not in cached and (
                    'architectural_type' in cached or 'artifacts_type' in cached or 'landscape_type' in cached
                ):
                    attrs = cached
                    skipped += 1
            except:
                pass

        if not attrs:
            prompt = build_prompt(et, pid)
            if not prompt:
                attrs = template_fallback(et, type_stats)
                failed += 1
            else:
                t0 = time.time()
                resp = call_llm(prompt) or ""
                elapsed = time.time() - t0
                parsed = parse_json(resp)
                if parsed and any(k in parsed for k in ['architectural_type', 'artifacts_type', 'landscape_type']):
                    attrs = validate_attrs(parsed, et)
                    processed += 1
                else:
                    attrs = template_fallback(et, type_stats)
                    failed += 1

                try:
                    with open(cache_file, 'w', encoding='utf-8') as f:
                        json.dump(attrs, f, ensure_ascii=False)
                except Exception as e:
                    print(f"  [{pid}] cache err: {e}", flush=True)

                if (i + 1) % 10 == 0 or i < 3:
                    eta = (total - i - 1) * (time.time() - t_start) / (i + 1)
                    print(f'  [{i+1}/{total}] {pid} type={et} LLM={elapsed:.1f}s '
                          f'ok={processed} fail={failed} cache={skipped} ETA={eta/60:.1f}min', flush=True)

        t2_results[pid] = attrs

    print(f'\n[3] 阶段2完成: LLM生成{processed}条, 失败回退{failed}条, 复用cache{skipped}条', flush=True)

    # 合并任务一+任务二
    print(f'\n[4] 合并任务一+任务二', flush=True)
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
                        "entities": data.get("entities", []) or [],
                        "relations": data.get("relations", []) or [],
                        "target_attrs": {}
                    }
            except:
                pass

    all_results = []
    for s in test_samples:
        pid = s['id']
        if pid in t1_results:
            all_results.append(t1_results[pid])
        elif pid in t2_results:
            all_results.append({
                "id": pid,
                "entities": [],
                "relations": [],
                "target_attrs": t2_results[pid]
            })
        else:
            all_results.append({"id": pid, "entities": [], "relations": [], "target_attrs": {}})

    # 写CSV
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

    # 写JSONL
    with open(OUTPUT_JSONL, 'w', encoding='utf-8') as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    print(f'\n[5] 提交文件已生成:', flush=True)
    print(f'  CSV:  {OUTPUT_CSV}', flush=True)
    print(f'  JSONL: {OUTPUT_JSONL}', flush=True)
    print(f'  任务一: {len(t1_results)} 条', flush=True)
    print(f'  任务二: {len(t2_results)} 条 (成功{processed-skip}条, 模板回退{failed}条)', flush=True)
    print(f'  总计: {len(all_results)} 条', flush=True)

    # 验证CSV格式
    print(f'\n[6] 验证CSV前2行:', flush=True)
    with open(OUTPUT_CSV, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 3: break
            print(f'  line{i}: {line[:200]}{"..." if len(line)>200 else ""}', flush=True)


if __name__ == '__main__':
    main()

"""VL 中文输出修复 + 合并提交文件

流程:
  1. 加载 Qwen2.5-VL-3B 模型
  2. 处理 202 条图片条目 (architectural_spot/artifacts/landscape)
  3. 用强化中文 prompt 确保输出简短标准的中文
  4. 缓存 VL 结果到 cache_vl_bert/
  5. 与 submit_bert.jsonl 的 passage 结果合并
  6. 输出完整提交文件 submit_bert_vl.jsonl + submit_bert_vl.csv

用法:
  python run_vl_bert.py              # 全量跑（重用缓存）
  python run_vl_bert.py --force      # 强制重新跑所有图片
  python run_vl_bert.py --merge-only # 仅合并已有缓存，不跑模型
"""
import os, sys, json, re, time, csv, argparse
import torch
from PIL import Image
from io import BytesIO
import requests
from collections import Counter, defaultdict
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

# ========== 路径 ==========
BASE = r"E:\ccks\KG"
TEST_PATH = os.path.join(BASE, "dataset-b", "dataset", "test_b.jsonl")
SUBMIT_PATH = os.path.join(BASE, "submit_bert.jsonl")
MODEL_PATH = "E:/models/Qwen2.5-VL-3B-Instruct"
CACHE_DIR = os.path.join(BASE, "cache_vl_bert")
OUTPUT_JSONL = os.path.join(BASE, "submit_bert_vl.jsonl")
OUTPUT_CSV = os.path.join(BASE, "submit_bert_vl.csv")
os.makedirs(CACHE_DIR, exist_ok=True)


# ========== 改进的中文 Prompt ==========
# 关键修改: 明确要求 "仅输出中文，用2-6字短词描述具体特征"
# 避免模型输出长句或英文

PROMPT_ARCH = """请仔细观察这张中国建筑图片。

输出JSON（仅JSON，不要任何说明文字）：
{
  "architectural_type": {
    "type_name": "从以下选: 民居建筑/园林建筑/宫殿衙署/宗教建筑/祭祀坛庙/纪念性建筑/近现代建筑",
    "sub_type": "具体子类型，如: 皇家宫殿/私家园林/土楼围屋/民间祠堂/四合院/庙宇/塔/桥梁"
  },
  "architectural_style": {
    "style_name": "从以下选: 徽派建筑/晋派建筑/江南园林/藏式建筑/闽派建筑/岭南建筑/川西民居/客家建筑/明清官式/现代建筑",
    "sub_style": "风格子类型"
  },
  "visual_features": [
    {"visual_elements": "屋顶形式/墙体与立面/门窗装饰/色彩氛围/结构构架/屋面材质/院落空间/彩绘装饰", "specific_feature": "用2-6字中文短词描述，如: 歇山顶/灰瓦/白墙/飞檐/雕梁画栋/小青瓦/彩画/马头墙"},
    ...至少5条
  ]
}

要求:
- 全部用中文，specific_feature 用2-6字短词
- visual_features 至少5条
- 不知道的字段填空字符串"""""


PROMPT_ART = """请仔细观察这张中国文物图片。

输出JSON（仅JSON，不要任何说明文字）：
{
  "artifacts_type": {
    "type_name": "从以下选: 陶瓷器/文房用具/书画/雕塑造像/金属器/漆器/家具/玉石器",
    "sub_type": "具体子类型，如: 唐三彩/青花瓷/印泥盒/绘画/金铜佛造像/画像石/玉璧/铜镜"
  },
  "visual_features": [
    {"visual_elements": "表面工艺/功能器型/材质质感/颜色主调/纹饰主题/造型轮廓/装饰细节", "specific_feature": "用2-6字中文短词描述，如: 彩绘/模铸/瓷光/墨黑/花鸟鱼虫/圆形/雕刻"},
    ...至少5条
  ]
}

要求:
- 全部用中文，specific_feature 用2-6字短词
- visual_features 至少5条
- 不知道的字段填空字符串"""""


PROMPT_LAND = """请仔细观察这张自然景观图片。

输出JSON（仅JSON，不要任何说明文字）：
{
  "landscape_type": {
    "type_name": "从以下选: 地质奇观/水域风光/天象季相景观/生态景观/名山胜岳",
    "sub_type": "具体子类型，如: 溶洞景区/观光游憩河段/湖泊景区/草原景区/雪山/峡谷"
  },
  "landscape_style": [
    {"style_name": "地貌成因/景观气质/地域自然带", "sub_style": "用2-6字中文短词描述"}
  ],
  "visual_features": [
    {"visual_elements": "地貌形态/地表基质/植被类型/主色调/空间层次/水体形态/天空状态", "specific_feature": "用2-6字中文短词描述，如: 喀斯特石柱/蓝色系/远景层次/山+水/云海"},
    ...至少5条
  ]
}

要求:
- 全部用中文，specific_feature 用2-6字短词
- landscape_style 至少2条，visual_features 至少5条
- 不知道的字段填空字符串"""""

PROMPTS = {
    "architectural_spot": PROMPT_ARCH,
    "artifacts": PROMPT_ART,
    "landscape": PROMPT_LAND,
}


# ========== 工具函数 ==========

def parse_json(response):
    """解析 VL 输出的 JSON"""
    if response is None: return {}
    response = response.strip()
    if not response: return {}
    # 尝试完整解析
    try:
        d = json.loads(response)
        if isinstance(d, dict): return d
    except: pass
    # 尝试提取 ```json ... ```
    m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
    if m:
        try: return json.loads(m.group(1))
        except: pass
    # 尝试提取最外层 {}
    m = re.search(r'\{.*\}', response, re.DOTALL)
    if m:
        try: return json.loads(m.group())
        except: pass
    return {}


def call_vl(processor, model, image_url, entity_type, retry=2):
    """调用 Qwen2.5-VL-3B 处理图片，返回 Chinese target_attrs"""
    if entity_type not in PROMPTS:
        return {}
    prompt = PROMPTS[entity_type]
    
    for attempt in range(retry):
        try:
            # 下载图片
            r = requests.get(image_url, timeout=30,
                           headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code != 200:
                print(f"    [网络] HTTP {r.status_code}, retry {attempt+1}", flush=True)
                continue
            image = Image.open(BytesIO(r.content)).convert("RGB")
            
            # 缩小图片加速 (保持宽高比)
            max_size = 448
            if max(image.size) > max_size:
                ratio = max_size / max(image.size)
                new_size = (int(image.size[0] * ratio), int(image.size[1] * ratio))
                image = image.resize(new_size, Image.LANCZOS)
            
            # 构造消息
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt}
                ]
            }]
            
            # 推理
            text = processor.apply_chat_template(messages, tokenize=False,
                                                add_generation_prompt=True)
            inputs = processor(text=[text], images=[image], padding=True,
                             return_tensors="pt").to(model.device)
            
            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs, max_new_tokens=800,
                    do_sample=False, temperature=1.0
                )
            
            gen_ids = [out_ids[len(in_ids):]
                      for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
            out = processor.batch_decode(gen_ids, skip_special_tokens=True)[0] or ""
            
            # 解析
            result = parse_json(out)
            if result:
                return result
            print(f"    [解析失败] raw={out[:100]}...", flush=True)
            
        except Exception as e:
            print(f"    [错误] {e}, retry {attempt+1}", flush=True)
            time.sleep(2)
    
    return {}


def load_type_stats(train_path):
    """从训练集加载各类型的统计模板（fallback用）"""
    type_stats = defaultdict(lambda: defaultdict(list))
    with open(train_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            s = json.loads(line)
            if 'passage' in s: continue
            t = s['type']
            ta = s.get('target_attrs', {})
            for k, v in ta.items():
                if isinstance(v, dict):
                    for fk in ['type_name', 'sub_type', 'style_name', 'sub_style']:
                        if v.get(fk):
                            type_stats[t][f'{k}_{fk}'].append(v[fk])
                elif isinstance(v, list):
                    for it in v:
                        if isinstance(it, dict):
                            for fk in ['visual_elements', 'specific_feature', 'style_name', 'sub_style']:
                                if it.get(fk):
                                    type_stats[t][f'{k}_{fk}'].append(it[fk])
    return type_stats


def template_fallback(entity_type, type_stats):
    """基于训练集模板的 fallback"""
    stats = type_stats.get(entity_type, {})
    result = {}
    
    if entity_type == "architectural_spot":
        type_names = stats.get("architectural_type_type_name", [])
        sub_types = stats.get("architectural_type_sub_type", [])
        style_names = stats.get("architectural_style_style_name", [])
        sub_styles = stats.get("architectural_style_sub_style", [])
        elems = stats.get("visual_features_visual_elements", [])
        feats = stats.get("visual_features_specific_feature", [])
        result = {
            "architectural_type": {
                "type_name": Counter(type_names).most_common(1)[0][0] if type_names else "",
                "sub_type": Counter(sub_types).most_common(1)[0][0] if sub_types else ""
            },
            "architectural_style": {
                "style_name": Counter(style_names).most_common(1)[0][0] if style_names else "",
                "sub_style": Counter(sub_styles).most_common(1)[0][0] if sub_styles else ""
            },
            "visual_features": []
        }
        n = max(len(elems), len(feats), 5)
        for i in range(n):
            e = Counter(elems).most_common(1)[0][0] if elems else ""
            f = Counter(feats).most_common(1)[0][0] if feats else ""
            if i < len(elems):
                e = elems[i]
            if i < len(feats):
                f = feats[i]
            result["visual_features"].append({
                "visual_elements": e,
                "specific_feature": f
            })
    elif entity_type == "artifacts":
        type_names = stats.get("artifacts_type_type_name", [])
        sub_types = stats.get("artifacts_type_sub_type", [])
        elems = stats.get("visual_features_visual_elements", [])
        feats = stats.get("visual_features_specific_feature", [])
        result = {
            "artifacts_type": {
                "type_name": Counter(type_names).most_common(1)[0][0] if type_names else "",
                "sub_type": Counter(sub_types).most_common(1)[0][0] if sub_types else ""
            },
            "visual_features": []
        }
        n = max(len(elems), len(feats), 5)
        for i in range(n):
            e = elems[i] if i < len(elems) else ""
            f = feats[i] if i < len(feats) else ""
            result["visual_features"].append({
                "visual_elements": e,
                "specific_feature": f
            })
    elif entity_type == "landscape":
        type_names = stats.get("landscape_type_type_name", [])
        sub_types = stats.get("landscape_type_sub_type", [])
        style_names = stats.get("landscape_style_style_name", [])
        sub_styles = stats.get("landscape_style_sub_style", [])
        elems = stats.get("visual_features_visual_elements", [])
        feats = stats.get("visual_features_specific_feature", [])
        result = {
            "landscape_type": {
                "type_name": Counter(type_names).most_common(1)[0][0] if type_names else "",
                "sub_type": Counter(sub_types).most_common(1)[0][0] if sub_types else ""
            },
            "landscape_style": [],
            "visual_features": []
        }
        for i in range(3):
            sn = style_names[i] if i < len(style_names) else ""
            ss = sub_styles[i] if i < len(sub_styles) else ""
            result["landscape_style"].append({"style_name": sn, "sub_style": ss})
        n = max(len(elems), len(feats), 5)
        for i in range(n):
            e = elems[i] if i < len(elems) else ""
            f = feats[i] if i < len(feats) else ""
            result["visual_features"].append({
                "visual_elements": e,
                "specific_feature": f
            })
    return result


# ========== 主流程 ==========

def run_vl(force=False):
    """加载模型并处理所有图片条目"""
    print("=" * 60)
    print("加载 Qwen2.5-VL-3B-Instruct ...", flush=True)
    print("=" * 60)
    
    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    print(f"模型加载完成! 设备: {model.device}", flush=True)
    
    # 读测试集
    test_data = []
    with open(TEST_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            d = json.loads(line.strip())
            if d: test_data.append(d)
    
    img_samples = [d for d in test_data if 'passage' not in d]
    print(f"\n测试集: {len(test_data)} 总, {len(img_samples)} 图片条目", flush=True)
    
    # 加载训练集模板（fallback用）
    train_path = os.path.join(BASE, "dataset-b", "dataset", "train.jsonl")
    type_stats = load_type_stats(train_path)
    
    # 统计
    img_types = Counter(s.get('type', '') for s in img_samples)
    print(f"图片类型分布: {dict(img_types)}", flush=True)
    
    # 逐条处理
    vl_results = {}
    total = len(img_samples)
    t_start = time.time()
    
    for i, s in enumerate(img_samples):
        pid = s['id']
        entity_type = s.get('type', '')
        mp = s.get('media_paths', '')
        url = mp if isinstance(mp, str) else (mp[0] if mp else '')
        if not url: url = ''
        
        cache_file = os.path.join(CACHE_DIR, f"{pid}.json")
        
        # 检查缓存
        if not force and os.path.exists(cache_file):
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    attrs = json.load(f)
                if attrs and isinstance(attrs, dict):
                    vl_results[pid] = attrs
                    if (i+1) % 20 == 0:
                        print(f"  [{i+1}/{total}] {pid} (cached)", flush=True)
                    continue
            except: pass
        
        # 调用 VL 模型
        attrs = {}
        if url and entity_type in PROMPTS:
            t0 = time.time()
            attrs = call_vl(processor, model, url, entity_type)
            elapsed = time.time() - t0
            print(f"  [{i+1}/{total}] {pid} type={entity_type} VL={elapsed:.1f}s ok={bool(attrs)}", flush=True)
            
            # 缓存
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(attrs, f, ensure_ascii=False)
        
        # fallback
        if not attrs:
            attrs = template_fallback(entity_type, type_stats)
            print(f"  [{i+1}/{total}] {pid} (fallback)", flush=True)
        
        vl_results[pid] = attrs
    
    total_time = time.time() - t_start
    avg_time = total_time / total
    ok_count = sum(1 for v in vl_results.values() if v)
    print(f"\n[VL 完成] {ok_count}/{total} 有内容, 总耗时 {total_time:.0f}s (平均 {avg_time:.1f}s/条)", flush=True)
    
    return vl_results


def merge_and_output(vl_results=None):
    """合并 VL 结果 + passage 数据，输出提交文件"""
    print("\n" + "=" * 60)
    print("合并提交文件 ...", flush=True)
    print("=" * 60)
    
    # 读测试集保持顺序
    test_data = []
    with open(TEST_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            d = json.loads(line.strip())
            if d: test_data.append(d)
    
    # 读 passage 提交
    submit_map = {}
    with open(SUBMIT_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            d = json.loads(line.strip())
            if d: submit_map[d['id']] = d
    
    # 如果没有传入 VL 结果，从缓存读取（支持多路径fallback）
    if vl_results is None:
        vl_results = {}
        cache_fallback_dirs = [CACHE_DIR,
                               os.path.join(BASE, "cache_b_v20"),
                               os.path.join(BASE, "cache_b_v10")]
        for d in test_data:
            pid = d['id']
            if 'passage' not in d:
                attrs = {}
                for cache_dir in cache_fallback_dirs:
                    cache_file = os.path.join(cache_dir, f"{pid}.json")
                    if os.path.exists(cache_file):
                        try:
                            with open(cache_file, 'r', encoding='utf-8') as f:
                                data = json.load(f)
                            if 'target_attrs' in data:
                                attrs = data['target_attrs']
                            elif any(k in data for k in ['artifacts_type', 'architectural_type', 'landscape_type']):
                                attrs = data
                            if attrs:
                                break
                        except: pass
                if attrs:
                    vl_results[pid] = attrs
    
    # 按测试集顺序构建输出
    output = []
    passage_count = img_ok = img_total = 0
    for d in test_data:
        pid = d['id']
        if 'passage' in d:
            # passage 条目: 使用 submit_bert.jsonl 的数据
            if pid in submit_map:
                item = submit_map[pid].copy()
            else:
                item = {'id': pid, 'entities': [], 'relations': [], 'target_attrs': {}}
            passage_count += 1
        else:
            # 图片条目: VL 结果
            img_total += 1
            attrs = vl_results.get(pid, {})
            if attrs:
                img_ok += 1
            item = {
                'id': pid,
                'entities': [],
                'relations': [],
                'target_attrs': attrs
            }
        output.append(item)
    
    # 统计
    total_rels = sum(len(item.get('relations', [])) for item in output)
    print(f"\n[统计]")
    print(f"  passage: {passage_count} 条, {total_rels} 个关系")
    print(f"  图片: {img_total} 条, 有属性: {img_ok}/{img_total}")
    
    # 输出 JSONL
    with open(OUTPUT_JSONL, 'w', encoding='utf-8') as f:
        for item in output:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"\n[输出] JSONL: {OUTPUT_JSONL} ({os.path.getsize(OUTPUT_JSONL)//1024}KB)")
    
    # 输出 CSV
    with open(OUTPUT_CSV, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'entities', 'relations', 'target_attrs'])
        csv_rows = 0
        for item in output:
            writer.writerow([
                item['id'],
                json.dumps(item.get('entities', []), ensure_ascii=False),
                json.dumps(item.get('relations', []), ensure_ascii=False),
                json.dumps(item.get('target_attrs', {}), ensure_ascii=False) if item.get('target_attrs') else ''
            ])
            csv_rows += 1
    print(f"[输出] CSV:  {OUTPUT_CSV} ({os.path.getsize(OUTPUT_CSV)//1024}KB)")
    
    # 自动对比旧文件
    old_jsonl = SUBMIT_PATH
    old_size = os.path.getsize(old_jsonl) // 1024
    new_size = os.path.getsize(OUTPUT_JSONL) // 1024
    print(f"\n[对比]")
    print(f"  {os.path.basename(old_jsonl)}: {old_size}KB (passage 有, 图片空)")
    print(f"  {os.path.basename(OUTPUT_JSONL)}: {new_size}KB (passage+VL)")


def main():
    parser = argparse.ArgumentParser(description="VL 中文输出修复 + 合并提交")
    parser.add_argument('--force', action='store_true', help='强制重新跑所有图片')
    parser.add_argument('--merge-only', action='store_true', help='仅合并已有缓存，不跑模型')
    args = parser.parse_args()
    
    if args.merge_only:
        # 仅合并
        merge_and_output(vl_results=None)
    else:
        # 跑 VL + 合并
        vl_results = run_vl(force=args.force)
        merge_and_output(vl_results)


if __name__ == '__main__':
    main()

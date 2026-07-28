# ================== Cell 8: 任务二 - 视觉属性抽取 (真看图) ==================
import json, re, time, os, requests
from PIL import Image
from io import BytesIO

def build_t2_prompt(entity_type, fewshot_examples, has_image=True):
    """任务二prompt: 真实VL模型看图, 输出target_attrs"""
    ex_text = ""
    for i, s in enumerate(fewshot_examples[:2]):
        ex_attrs = s.get('target_attrs', {})
        ex_text += f"\n【示例{i+1} - {entity_type}】\n{json.dumps(ex_attrs, ensure_ascii=False)}"

    if entity_type == "architectural_spot":
        schema = '''{"architectural_type": {"type_name": "建筑类型(从: 民居建筑/园林建筑/宫殿衙署/宗教建筑/祭祀坛庙/纪念性建筑/近现代建筑)", "sub_type": "具体子类型"}, "architectural_style": {"style_name": "建筑风格(从: 徽派建筑/晋派建筑/江南园林/藏式建筑/闽派建筑/岭南建筑/川西民居/客家建筑/明清官式/现代建筑)", "sub_style": "风格子类型"}, "visual_features": [{"visual_elements": "视觉类别", "specific_feature": "具体特征"}, ...至少5条]}'''
    elif entity_type == "artifacts":
        schema = '''{"artifacts_type": {"type_name": "文物类别(从: 陶瓷器/文房用具/书画/雕塑造像/金属器/漆器/家具/玉石器)", "sub_type": "具体子类型"}, "visual_features": [{"visual_elements": "视觉类别", "specific_feature": "具体特征"}, ...至少5条]}'''
    elif entity_type == "landscape":
        schema = '''{"landscape_type": {"type_name": "景观大类(从: 地质奇观/水域风光/天象季相景观/生态景观/名山胜岳)", "sub_type": "具体子类型"}, "landscape_style": [{"style_name": "景观维度", "sub_style": "具体风格"}, ...至少2条], "visual_features": [{"visual_elements": "视觉类别", "specific_feature": "具体特征"}, ...至少5条]}'''
    else:
        return ""

    img_hint = "请仔细观察这张图片的视觉细节" if has_image else "请根据实体名称"
    return f"""你是中国文旅视觉属性抽取专家。{img_hint}, 参考示例, 生成符合schema的target_attrs JSON。

{ex_text}

【任务】类型={entity_type}

{schema}

只输出严格JSON(不要任何解释):"""


def parse_json_t2(text):
    if not text: return {}
    text = text.strip()
    text = re.sub(r'^```(?:json)?\s*', '', text)
    text = re.sub(r'\s*```\s*$', '', text)
    try:
        d = json.loads(text)
        if isinstance(d, dict): return d
    except: pass
    m = re.search(r'\{[\s\S]*\}', text)
    if m:
        try: return json.loads(m.group())
        except: pass
    return {}


def validate_t2(attrs, entity_type):
    """校验 + 补默认"""
    if not isinstance(attrs, dict): return None
    if entity_type == "architectural_spot":
        if "architectural_type" not in attrs: return None
        if "visual_features" not in attrs or len(attrs.get("visual_features", [])) < 1: return None
    elif entity_type == "artifacts":
        if "artifacts_type" not in attrs: return None
        if "visual_features" not in attrs or len(attrs.get("visual_features", [])) < 1: return None
    elif entity_type == "landscape":
        if "landscape_type" not in attrs: return None
        if "visual_features" not in attrs or len(attrs.get("visual_features", [])) < 1: return None
    return attrs


def call_vl(image_url, prompt, max_size=896, max_new_tokens=1500):
    """调用VL模型真实看图"""
    try:
        r = requests.get(image_url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200: return None
        image = Image.open(BytesIO(r.content)).convert("RGB")
        if max(image.size) > max_size:
            ratio = max_size / max(image.size)
            new_size = (int(image.size[0] * ratio), int(image.size[1] * ratio))
            image = image.resize(new_size, Image.LANCZOS)
    except Exception as e:
        print(f"  [图片下载err] {e}", flush=True)
        return None

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt}
        ]
    }]
    text = processor_t2.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor_t2(text=[text], images=[image], padding=True, return_tensors="pt").to(model_t2.device)

    with torch.no_grad():
        out = model_t2.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
        )
    gen = out[0][len(inputs.input_ids[0]):]
    return processor_t2.decode(gen, skip_special_tokens=True)


# === 主循环 ===
print(f"\n[任务二] {len(t2_samples)}条 image, VL-7B真看图...")
t2_results = {}
processed, skipped, failed, img_failed = 0, 0, 0, 0
t_start = time.time()

for i, s in enumerate(t2_samples):
    pid = s['id']
    et = s.get('type', '')
    cache_file = f"{CACHE_DIR}/{pid}.json"

    # 复用cache
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                d = json.load(f)
            if isinstance(d, dict) and 'entities' not in d and any(k in d for k in ['architectural_type','artifacts_type','landscape_type']):
                t2_results[pid] = d
                skipped += 1
                continue
        except: pass

    image_url = s.get('media_paths', [None])[0] if s.get('media_paths') else None
    if not image_url:
        t2_results[pid] = {}
        img_failed += 1
        continue

    fewshot = T2_FEWSHOT.get(et, [])
    prompt = build_t2_prompt(et, fewshot, has_image=True)

    try:
        t0 = time.time()
        resp = call_vl(image_url, prompt)
        elapsed = time.time() - t0

        if resp is None:
            t2_results[pid] = {}
            img_failed += 1
            continue

        parsed = parse_json_t2(resp)
        validated = validate_t2(parsed, et)
        if validated:
            t2_results[pid] = validated
            processed += 1
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(validated, f, ensure_ascii=False)
        else:
            t2_results[pid] = {}
            failed += 1

        if (i+1) % 10 == 0 or i < 3:
            eta = (len(t2_samples) - i - 1) * (time.time() - t_start) / (i+1)
            print(f"  [{i+1}/{len(t2_samples)}] {pid} type={et} LLM={elapsed:.1f}s "
                  f"ok={processed} fail={failed} img_err={img_failed} skip={skipped} "
                  f"ETA={eta/60:.1f}min", flush=True)
    except Exception as e:
        print(f"  [{pid}] 错误: {e}", flush=True)
        t2_results[pid] = {}

print(f"\n✓ 任务二完成: VL成功{processed} + 复用{skipped} + 失败{failed} + 图片错{img_failed}, "
      f"用时 {(time.time()-t_start)/60:.1f}min")

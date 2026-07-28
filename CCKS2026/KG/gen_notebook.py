"""生成B榜v2.0的完整.ipynb文件
方案: 数据以b64+gzip压缩形式嵌入到notebook第一个cell, 运行后自动解压
"""
import json, base64, gzip, os

# 读取压缩后的b64数据
with open(r'E:\ccks\KG\colab_train.jsonl.b64.gz', 'r', encoding='utf-8') as f:
    train_b64 = f.read()
with open(r'E:\ccks\KG\colab_test_b.jsonl.b64.gz', 'r', encoding='utf-8') as f:
    test_b64 = f.read()

print(f"train b64: {len(train_b64)/1024:.1f}KB")
print(f"test b64: {len(test_b64)/1024:.1f}KB")
print(f"总计: {(len(train_b64)+len(test_b64))/1024:.1f}KB")


def make_code_cell(source_lines, outputs=None):
    """生成一个code cell"""
    cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"id": "", "colab": {"base_uri": "https://localhost:8080/"}},
        "outputs": outputs or [],
        "source": source_lines if isinstance(source_lines, list) else [source_lines]
    }
    return cell


def make_md_cell(source_lines):
    """生成一个markdown cell"""
    if isinstance(source_lines, str):
        source_lines = [source_lines]
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source_lines
    }


# ====== Cell 1: 标题 (markdown) ======
c1_source = [
    "# 🎯 CCKS 2026 B榜 v2.0 - 升级方案\n",
    "\n",
    "**目标**: 用 Qwen2.5-14B (任务一) + Qwen2.5-VL-7B (任务二) 替换v1.0\n",
    "\n",
    "**预计耗时**: 30-40分钟 (A100) / 1.5小时 (T4)\n",
    "\n",
    "**流程**:\n",
    "1. Cell 1-2: 数据准备 (内嵌压缩数据, 自动解压)\n",
    "2. Cell 3-4: 安装依赖 + GPU检测\n",
    "3. Cell 5: 下载模型\n",
    "4. Cell 6-7: 任务一 (实体关系抽取)\n",
    "5. Cell 8-9: 任务二 (视觉属性抽取)\n",
    "6. Cell 10-11: 合并 + 下载提交\n",
    "\n",
    "**重要**: 运行前请确认 运行时 → 更改运行时类型 → **GPU** (T4/A100)\n"
]

# ====== Cell 2: 数据准备 (内嵌b64数据) ======
# 把数据分成多个cell防止单cell超长
train_b64_lines = [train_b64[i:i+1000] for i in range(0, len(train_b64), 1000)]
test_b64_lines = [test_b64[i:i+1000] for i in range(0, len(test_b64), 1000)]

# Cell 2a: 解压train数据
c2a_source = [
    "\"\"\"Cell 2a: 解压内嵌的train.jsonl数据 (gzip+base64)\"\"\"\n",
    "import base64, gzip, os\n",
    "\n",
    "os.makedirs('/content/dataset-b/dataset', exist_ok=True)\n",
    "\n",
    "# ====== 训练集 (200条) ======\n",
    "_train_b64 = \"\"\"\n"
] + train_b64_lines + [
    "\"\"\"\n",
    "\n",
    "_train_data = gzip.decompress(base64.b64decode(_train_b64))\n",
    "with open('/content/dataset-b/dataset/train.jsonl', 'wb') as f:\n",
    "    f.write(_train_data)\n",
    "print(f'✓ train.jsonl: {len(_train_data)/1024:.1f}KB 解压完成')\n"
]

# Cell 2b: 解压test_b数据
c2b_source = [
    "\"\"\"Cell 2b: 解压内嵌的test_b.jsonl数据 (gzip+base64)\"\"\"\n",
    "import base64, gzip, os\n",
    "\n",
    "# ====== 测试集 (402条) ======\n",
    "_test_b64 = \"\"\"\n"
] + test_b64_lines + [
    "\"\"\"\n",
    "\n",
    "_test_data = gzip.decompress(base64.b64decode(_test_b64))\n",
    "with open('/content/dataset-b/dataset/test_b.jsonl', 'wb') as f:\n",
    "    f.write(_test_data)\n",
    "print(f'✓ test_b.jsonl: {len(_test_data)/1024:.1f}KB 解压完成')\n",
    "\n",
    "# 验证\n",
    "import json\n",
    "with open('/content/dataset-b/dataset/test_b.jsonl', 'r', encoding='utf-8') as f:\n",
    "    samples = [json.loads(l) for l in f if l.strip()]\n",
    "print(f'  总样本: {len(samples)}条')\n",
    "print(f'  任务一(passage): {sum(1 for s in samples if \"passage\" in s)}')\n",
    "print(f'  任务二(image): {sum(1 for s in samples if \"passage\" not in s)}')\n"
]

# ====== Cell 3: 安装依赖 ======
c3_source = [
    "!pip install -q transformers accelerate bitsandbytes 2>&1 | tail -3\n",
    "!pip install -q qwen-vl-utils 2>&1 | tail -3\n",
    "\n",
    "import torch\n",
    "print(f'PyTorch: {torch.__version__}')\n",
    "print(f'CUDA: {torch.cuda.is_available()}')\n",
    "if torch.cuda.is_available():\n",
    "    print(f'GPU: {torch.cuda.get_device_name(0)}')\n",
    "    print(f'显存: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB')\n"
]

# ====== Cell 4: 配置 + few-shot ======
c4_source = [
    "\"\"\"Cell 4: 全局配置 + few-shot 准备\"\"\"\n",
    "import json, os, re, csv, time, random\n",
    "from collections import Counter, defaultdict\n",
    "\n",
    "BASE = '/content/dataset-b/dataset'\n",
    "TRAIN_PATH = f'{BASE}/train.jsonl'\n",
    "TEST_PATH = f'{BASE}/test_b.jsonl'\n",
    "OUTPUT_CSV = f'{BASE}/submit_v2.0.csv'\n",
    "OUTPUT_JSONL = f'{BASE}/submit_v2.0.jsonl'\n",
    "CACHE_DIR = '/content/cache_b_v20'\n",
    "os.makedirs(CACHE_DIR, exist_ok=True)\n",
    "\n",
    "random.seed(42)\n",
    "test_samples, train_samples = [], []\n",
    "with open(TEST_PATH, 'r', encoding='utf-8') as f:\n",
    "    for line in f:\n",
    "        line = line.strip()\n",
    "        if not line: continue\n",
    "        test_samples.append(json.loads(line))\n",
    "with open(TRAIN_PATH, 'r', encoding='utf-8') as f:\n",
    "    for line in f:\n",
    "        line = line.strip()\n",
    "        if not line: continue\n",
    "        train_samples.append(json.loads(line))\n",
    "\n",
    "t1_samples = [s for s in test_samples if 'passage' in s]\n",
    "t2_samples = [s for s in test_samples if 'passage' not in s]\n",
    "print(f'测试集: {len(test_samples)}条 (任务一{len(t1_samples)} + 任务二{len(t2_samples)})')\n",
    "\n",
    "T1_FEWSHOT = random.sample([s for s in train_samples if 'passage' in s], 3)\n",
    "\n",
    "by_type = defaultdict(list)\n",
    "for s in train_samples:\n",
    "    if 'passage' not in s: by_type[s['type']].append(s)\n",
    "T2_FEWSHOT = {t: random.sample(lst, min(3, len(lst))) for t, lst in by_type.items()}\n",
    "\n",
    "type_stats = defaultdict(lambda: defaultdict(Counter))\n",
    "for s in [s for s in train_samples if 'passage' not in s]:\n",
    "    t = s.get('type', '')\n",
    "    ta = s.get('target_attrs', {})\n",
    "    for k, v in ta.items():\n",
    "        if isinstance(v, dict):\n",
    "            tn = v.get('type_name', '') or v.get('style_name', '')\n",
    "            st = v.get('sub_type', '') or v.get('sub_style', '')\n",
    "            if isinstance(tn, str) and tn: type_stats[t][k+'_name'].update([tn])\n",
    "            if isinstance(st, str) and st: type_stats[t][k+'_sub'].update([st])\n",
    "        elif isinstance(v, list):\n",
    "            for it in v:\n",
    "                if isinstance(it, dict):\n",
    "                    ve = it.get('visual_elements', '') or it.get('style_name', '')\n",
    "                    sf = it.get('specific_feature', '') or it.get('sub_style', '')\n",
    "                    if isinstance(ve, str) and ve: type_stats[t][k+'_elem'].update([ve])\n",
    "                    if isinstance(sf, str) and sf: type_stats[t][k+'_feat'].update([sf])\n",
    "\n",
    "print('✓ 配置完成')\n"
]

# ====== Cell 5: 下载模型 ======
c5_source = [
    "\"\"\"Cell 5: 下载模型 (用hf-mirror国内镜像)\"\"\"\n",
    "import os\n",
    "os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'\n",
    "os.environ['HUGGINGFACE_HUB_CACHE'] = '/content/hf_cache'\n",
    "\n",
    "from huggingface_hub import snapshot_download\n",
    "\n",
    "print('下载 Qwen2.5-14B-Instruct (任务一)...')\n",
    "MODEL_T1 = snapshot_download(\n",
    "    repo_id='Qwen/Qwen2.5-14B-Instruct',\n",
    "    cache_dir='/content/models',\n",
    "    allow_patterns=['*.json', '*.txt', '*.safetensors', 'tokenizer*'],\n",
    ")\n",
    "print(f'✓ 任务一模型: {MODEL_T1}')\n",
    "\n",
    "print('\\n下载 Qwen2.5-VL-7B-Instruct (任务二)...')\n",
    "MODEL_T2 = snapshot_download(\n",
    "    repo_id='Qwen/Qwen2.5-VL-7B-Instruct',\n",
    "    cache_dir='/content/models',\n",
    "    allow_patterns=['*.json', '*.txt', '*.safetensors', 'tokenizer*', 'preprocessor*', 'merges*', 'vocab*'],\n",
    ")\n",
    "print(f'✓ 任务二模型: {MODEL_T2}')\n",
    "\n",
    "# 保存路径供后续cell使用\n",
    "import json as _json\n",
    "_json.dump({'MODEL_T1': MODEL_T1, 'MODEL_T2': MODEL_T2}, open('/content/model_paths.json', 'w'))\n"
]

# ====== Cell 6: 加载14B ======
c6_source = [
    "\"\"\"Cell 6: 加载 Qwen2.5-14B-Instruct (任务一)\"\"\"\n",
    "import torch, json as _json\n",
    "from transformers import AutoModelForCausalLM, AutoTokenizer\n",
    "\n",
    "MODEL_T1 = _json.load(open('/content/model_paths.json'))['MODEL_T1']\n",
    "print(f'加载 {MODEL_T1}...')\n",
    "\n",
    "tokenizer_t1 = AutoTokenizer.from_pretrained(MODEL_T1, trust_remote_code=True)\n",
    "model_t1 = AutoModelForCausalLM.from_pretrained(\n",
    "    MODEL_T1,\n",
    "    torch_dtype=torch.bfloat16,\n",
    "    device_map='auto',\n",
    "    attn_implementation='flash_attention_2',\n",
    ")\n",
    "model_t1.eval()\n",
    "print(f'✓ 任务一模型已加载, 显存: {torch.cuda.memory_allocated()/1024**3:.1f}GB')\n"
]

# ====== Cell 7: 任务一执行 ======
c7_source = [
    "\"\"\"Cell 7: 任务一 - 实体关系抽取 (14B模型, 200条)\"\"\"\n",
    "import json, re, time, os\n",
    "\n",
    "def build_t1_prompt(passage, fewshot):\n",
    "    ex_text = ''\n",
    "    for i, s in enumerate(fewshot):\n",
    "        ents = s.get('entities', [])[:20]\n",
    "        rels = s.get('relations', [])[:8]\n",
    "        ex_text += f'\\n【示例{i+1}】\\n文本: {s[\"passage\"][:800]}\\n输出: {{\"entities\": {json.dumps(ents, ensure_ascii=False)}, \"relations\": {json.dumps(rels, ensure_ascii=False)}}} \\n'\n",
    "    return f'''你是中文实体关系抽取专家。请从给定文本中提取所有命名实体和它们之间的语义关系。\n",
    "\n",
    "{ex_text}\n",
    "\n",
    "【任务】\n",
    "文本: {passage}\n",
    "\n",
    "请严格按JSON格式输出(不要任何解释文字):\n",
    "{{\"entities\": [\"实体1\", \"实体2\", ...], \"relations\": [{{\"subject\": \"实体1\", \"description\": \"关系描述\", \"object\": \"实体2\"}}, ...]}}\n",
    "\n",
    "要求:\n",
    "1. entities: 至少15个, 细粒度, 包括人名/地名/机构/事件/时间等\n",
    "2. relations: 至少8个, 仅限文本中明确表述的语义关系\n",
    "3. entities要去重\n",
    "4. 严格JSON, 不要任何前缀文字\n",
    "'''\n",
    "\n",
    "def parse_json_t1(text):\n",
    "    if not text: return {}\n",
    "    text = text.strip()\n",
    "    text = re.sub(r'^```(?:json)?\\s*', '', text)\n",
    "    text = re.sub(r'\\s*```\\s*$', '', text)\n",
    "    try:\n",
    "        d = json.loads(text)\n",
    "        if isinstance(d, dict) and 'entities' in d: return d\n",
    "    except: pass\n",
    "    m = re.search(r'\\{[\\s\\S]*\\}', text)\n",
    "    if m:\n",
    "        try: return json.loads(m.group())\n",
    "        except: pass\n",
    "    return {}\n",
    "\n",
    "def dedup_t1(data):\n",
    "    entities = data.get('entities', []) or []\n",
    "    relations = data.get('relations', []) or []\n",
    "    seen, ue = set(), []\n",
    "    for e in entities:\n",
    "        if not e: continue\n",
    "        e = str(e).strip()\n",
    "        if e and e not in seen:\n",
    "            seen.add(e); ue.append(e)\n",
    "    seen_r, ur = set(), []\n",
    "    for r in relations:\n",
    "        if not isinstance(r, dict): continue\n",
    "        s = str(r.get('subject', '')).strip()\n",
    "        o = str(r.get('object', '')).strip()\n",
    "        d = str(r.get('description', '')).strip()\n",
    "        if not s or not o: continue\n",
    "        k = (s, o, d)\n",
    "        if k not in seen_r:\n",
    "            seen_r.add(k); ur.append(r)\n",
    "    return ue, ur\n",
    "\n",
    "def call_t1(passage, max_new_tokens=2000):\n",
    "    prompt = build_t1_prompt(passage, T1_FEWSHOT)\n",
    "    messages = [{'role': 'user', 'content': prompt}]\n",
    "    text = tokenizer_t1.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)\n",
    "    inputs = tokenizer_t1(text, return_tensors='pt', truncation=True, max_length=16000).to(model_t1.device)\n",
    "    with torch.no_grad():\n",
    "        out = model_t1.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=1.0,\n",
    "                                repetition_penalty=1.05)\n",
    "    gen = out[0][len(inputs.input_ids[0]):]\n",
    "    return tokenizer_t1.decode(gen, skip_special_tokens=True)\n",
    "\n",
    "print(f'[任务一] {len(t1_samples)}条 passage, 14B模型...')\n",
    "t1_results = {}\n",
    "skipped, processed = 0, 0\n",
    "t_start = time.time()\n",
    "\n",
    "for i, s in enumerate(t1_samples):\n",
    "    pid = s['id']\n",
    "    cache_file = f'{CACHE_DIR}/{pid}.json'\n",
    "    if os.path.exists(cache_file):\n",
    "        try:\n",
    "            with open(cache_file, 'r', encoding='utf-8') as f:\n",
    "                d = json.load(f)\n",
    "            if 'entities' in d:\n",
    "                t1_results[pid] = d; skipped += 1; continue\n",
    "        except: pass\n",
    "    try:\n",
    "        t0 = time.time()\n",
    "        resp = call_t1(s['passage'])\n",
    "        elapsed = time.time() - t0\n",
    "        raw = parse_json_t1(resp)\n",
    "        ents, rels = dedup_t1(raw)\n",
    "        data = {'entities': ents, 'relations': rels}\n",
    "        with open(cache_file, 'w', encoding='utf-8') as f:\n",
    "            json.dump(data, f, ensure_ascii=False)\n",
    "        t1_results[pid] = data\n",
    "        processed += 1\n",
    "        if (i+1) % 10 == 0 or i < 3:\n",
    "            eta = (len(t1_samples) - i - 1) * (time.time() - t_start) / (i+1)\n",
    "            print(f'  [{i+1}/{len(t1_samples)}] {pid} LLM={elapsed:.1f}s ents={len(ents)} rels={len(rels)} ETA={eta/60:.1f}min', flush=True)\n",
    "    except Exception as e:\n",
    "        print(f'  [{pid}] 错误: {e}', flush=True)\n",
    "        t1_results[pid] = {'entities': [], 'relations': []}\n",
    "\n",
    "print(f'\\n✓ 任务一完成: LLM {processed}条 + 复用 {skipped}条, 用时 {(time.time()-t_start)/60:.1f}min')\n",
    "\n",
    "# 释放显存\n",
    "del model_t1\n",
    "torch.cuda.empty_cache()\n",
    "print(f'显存: {torch.cuda.memory_allocated()/1024**3:.1f}GB')\n"
]

# ====== Cell 8: 加载VL-7B ======
c8_source = [
    "\"\"\"Cell 8: 加载 Qwen2.5-VL-7B-Instruct (任务二)\"\"\"\n",
    "import torch, json as _json\n",
    "from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor\n",
    "\n",
    "MODEL_T2 = _json.load(open('/content/model_paths.json'))['MODEL_T2']\n",
    "print(f'加载 {MODEL_T2}...')\n",
    "\n",
    "processor_t2 = AutoProcessor.from_pretrained(MODEL_T2, trust_remote_code=True)\n",
    "model_t2 = Qwen2_5_VLForConditionalGeneration.from_pretrained(\n",
    "    MODEL_T2, torch_dtype=torch.bfloat16, device_map='auto',\n",
    "    attn_implementation='flash_attention_2',\n",
    ")\n",
    "model_t2.eval()\n",
    "print(f'✓ 任务二模型已加载, 显存: {torch.cuda.memory_allocated()/1024**3:.1f}GB')\n"
]

# ====== Cell 9: 任务二执行 ======
c9_source = [
    "\"\"\"Cell 9: 任务二 - 视觉属性抽取 (VL-7B真看图, 202条)\"\"\"\n",
    "import json, re, time, os, requests\n",
    "from PIL import Image\n",
    "from io import BytesIO\n",
    "\n",
    "def build_t2_prompt(entity_type, fewshot_examples):\n",
    "    ex_text = ''\n",
    "    for i, s in enumerate(fewshot_examples[:2]):\n",
    "        ex_text += f'\\n【示例{i+1} - {entity_type}】\\n{json.dumps(s.get(\"target_attrs\", {}), ensure_ascii=False)}'\n",
    "    if entity_type == 'architectural_spot':\n",
    "        schema = '{\"architectural_type\": {\"type_name\": \"建筑类型\", \"sub_type\": \"具体子类型\"}, \"architectural_style\": {\"style_name\": \"建筑风格\", \"sub_style\": \"风格子类型\"}, \"visual_features\": [{\"visual_elements\": \"视觉类别\", \"specific_feature\": \"具体特征\"}, ...至少5条]}'\n",
    "    elif entity_type == 'artifacts':\n",
    "        schema = '{\"artifacts_type\": {\"type_name\": \"文物类别\", \"sub_type\": \"具体子类型\"}, \"visual_features\": [{\"visual_elements\": \"视觉类别\", \"specific_feature\": \"具体特征\"}, ...至少5条]}'\n",
    "    elif entity_type == 'landscape':\n",
    "        schema = '{\"landscape_type\": {\"type_name\": \"景观大类\", \"sub_type\": \"具体子类型\"}, \"landscape_style\": [{\"style_name\": \"景观维度\", \"sub_style\": \"具体风格\"}, ...至少2条], \"visual_features\": [{\"visual_elements\": \"视觉类别\", \"specific_feature\": \"具体特征\"}, ...至少5条]}'\n",
    "    else:\n",
    "        return ''\n",
    "    return f'''你是中国文旅视觉属性抽取专家。请仔细观察图片, 参考示例, 生成符合schema的target_attrs JSON。\n",
    "\n",
    "{ex_text}\n",
    "\n",
    "【任务】类型={entity_type}\n",
    "\n",
    "{schema}\n",
    "\n",
    "只输出严格JSON(不要任何解释):'''\n",
    "\n",
    "def parse_json_t2(text):\n",
    "    if not text: return {}\n",
    "    text = text.strip()\n",
    "    text = re.sub(r'^```(?:json)?\\s*', '', text)\n",
    "    text = re.sub(r'\\s*```\\s*$', '', text)\n",
    "    try:\n",
    "        d = json.loads(text)\n",
    "        if isinstance(d, dict): return d\n",
    "    except: pass\n",
    "    m = re.search(r'\\{[\\s\\S]*\\}', text)\n",
    "    if m:\n",
    "        try: return json.loads(m.group())\n",
    "        except: pass\n",
    "    return {}\n",
    "\n",
    "def validate_t2(attrs, entity_type):\n",
    "    if not isinstance(attrs, dict): return None\n",
    "    type_keys = {'architectural_spot': 'architectural_type', 'artifacts': 'artifacts_type', 'landscape': 'landscape_type'}\n",
    "    if entity_type in type_keys and type_keys[entity_type] not in attrs: return None\n",
    "    if 'visual_features' not in attrs or len(attrs.get('visual_features', [])) < 1: return None\n",
    "    return attrs\n",
    "\n",
    "def call_vl(image_url, prompt, max_size=896, max_new_tokens=1500):\n",
    "    try:\n",
    "        r = requests.get(image_url, timeout=20, headers={'User-Agent': 'Mozilla/5.0'})\n",
    "        if r.status_code != 200: return None\n",
    "        image = Image.open(BytesIO(r.content)).convert('RGB')\n",
    "        if max(image.size) > max_size:\n",
    "            ratio = max_size / max(image.size)\n",
    "            image = image.resize((int(image.size[0]*ratio), int(image.size[1]*ratio)), Image.LANCZOS)\n",
    "    except Exception as e:\n",
    "        print(f'  [图片下载err] {e}', flush=True); return None\n",
    "    messages = [{'role': 'user', 'content': [{'type': 'image', 'image': image}, {'type': 'text', 'text': prompt}]}]\n",
    "    text = processor_t2.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)\n",
    "    inputs = processor_t2(text=[text], images=[image], padding=True, return_tensors='pt').to(model_t2.device)\n",
    "    with torch.no_grad():\n",
    "        out = model_t2.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=1.0)\n",
    "    gen = out[0][len(inputs.input_ids[0]):]\n",
    "    return processor_t2.decode(gen, skip_special_tokens=True)\n",
    "\n",
    "print(f'[任务二] {len(t2_samples)}条 image, VL-7B真看图...')\n",
    "t2_results = {}\n",
    "processed, skipped, failed, img_failed = 0, 0, 0, 0\n",
    "t_start = time.time()\n",
    "\n",
    "for i, s in enumerate(t2_samples):\n",
    "    pid = s['id']\n",
    "    et = s.get('type', '')\n",
    "    cache_file = f'{CACHE_DIR}/{pid}.json'\n",
    "    if os.path.exists(cache_file):\n",
    "        try:\n",
    "            with open(cache_file, 'r', encoding='utf-8') as f:\n",
    "                d = json.load(f)\n",
    "            if isinstance(d, dict) and 'entities' not in d and any(k in d for k in ['architectural_type','artifacts_type','landscape_type']):\n",
    "                t2_results[pid] = d; skipped += 1; continue\n",
    "        except: pass\n",
    "    image_url = s.get('media_paths', [None])[0] if s.get('media_paths') else None\n",
    "    if not image_url:\n",
    "        t2_results[pid] = {}; img_failed += 1; continue\n",
    "    fewshot = T2_FEWSHOT.get(et, [])\n",
    "    prompt = build_t2_prompt(et, fewshot)\n",
    "    try:\n",
    "        t0 = time.time()\n",
    "        resp = call_vl(image_url, prompt)\n",
    "        elapsed = time.time() - t0\n",
    "        if resp is None:\n",
    "            t2_results[pid] = {}; img_failed += 1; continue\n",
    "        parsed = parse_json_t2(resp)\n",
    "        validated = validate_t2(parsed, et)\n",
    "        if validated:\n",
    "            t2_results[pid] = validated\n",
    "            with open(cache_file, 'w', encoding='utf-8') as f:\n",
    "                json.dump(validated, f, ensure_ascii=False)\n",
    "            processed += 1\n",
    "        else:\n",
    "            t2_results[pid] = {}; failed += 1\n",
    "        if (i+1) % 10 == 0 or i < 3:\n",
    "            eta = (len(t2_samples) - i - 1) * (time.time() - t_start) / (i+1)\n",
    "            print(f'  [{i+1}/{len(t2_samples)}] {pid} type={et} LLM={elapsed:.1f}s ok={processed} fail={failed} skip={skipped} ETA={eta/60:.1f}min', flush=True)\n",
    "    except Exception as e:\n",
    "        print(f'  [{pid}] 错误: {e}', flush=True)\n",
    "        t2_results[pid] = {}\n",
    "\n",
    "print(f'\\n✓ 任务二完成: VL成功{processed} + 复用{skipped} + 失败{failed} + 图片错{img_failed}, 用时 {(time.time()-t_start)/60:.1f}min')\n"
]

# ====== Cell 10: 合并提交 ======
c10_source = [
    "\"\"\"Cell 10: 合并 + 生成提交文件 (CSV + JSONL)\"\"\"\n",
    "import json, csv, os\n",
    "\n",
    "all_results = []\n",
    "for s in test_samples:\n",
    "    pid = s['id']\n",
    "    if pid in t1_results:\n",
    "        d = t1_results[pid]\n",
    "        all_results.append({'id': pid, 'entities': d.get('entities', []) or [], 'relations': d.get('relations', []) or [], 'target_attrs': {}})\n",
    "    elif pid in t2_results:\n",
    "        all_results.append({'id': pid, 'entities': [], 'relations': [], 'target_attrs': t2_results[pid] or {}})\n",
    "    else:\n",
    "        all_results.append({'id': pid, 'entities': [], 'relations': [], 'target_attrs': {}})\n",
    "\n",
    "with open(OUTPUT_CSV, 'w', encoding='utf-8', newline='') as f:\n",
    "    writer = csv.writer(f, quoting=csv.QUOTE_ALL)\n",
    "    writer.writerow(['id', 'entities', 'relations', 'target_attrs'])\n",
    "    for r in all_results:\n",
    "        writer.writerow([r['id'], json.dumps(r['entities'], ensure_ascii=False), json.dumps(r['relations'], ensure_ascii=False), json.dumps(r['target_attrs'], ensure_ascii=False) if r['target_attrs'] else ''])\n",
    "\n",
    "with open(OUTPUT_JSONL, 'w', encoding='utf-8') as f:\n",
    "    for r in all_results:\n",
    "        f.write(json.dumps(r, ensure_ascii=False) + '\\n')\n",
    "\n",
    "t1_count = sum(1 for r in all_results if r['id'].startswith('p_'))\n",
    "t2_count = sum(1 for r in all_results if not r['id'].startswith('p_'))\n",
    "ents_avg = sum(len(r['entities']) for r in all_results) / max(t1_count, 1)\n",
    "rels_avg = sum(len(r['relations']) for r in all_results) / max(t1_count, 1)\n",
    "t2_ok = sum(1 for r in all_results if r['target_attrs'] and any(k in r['target_attrs'] for k in ['architectural_type','artifacts_type','landscape_type']))\n",
    "print(f'=== 提交文件已生成 ===')\n",
    "print(f'CSV: {OUTPUT_CSV}')\n",
    "print(f'JSONL: {OUTPUT_JSONL}')\n",
    "print(f'任务一: {t1_count}条, 平均entities={ents_avg:.1f}, relations={rels_avg:.1f}')\n",
    "print(f'任务二: {t2_count}条, 成功{t2_ok}条')\n",
    "print(f'总计: {len(all_results)}条')\n",
    "print(f'顺序匹配test_b.jsonl: {[s[\"id\"] for s in test_samples] == [r[\"id\"] for r in all_results]}')\n"
]

# ====== Cell 11: 下载 ======
c11_source = [
    "\"\"\"Cell 11: 下载提交文件\"\"\"\n",
    "from google.colab import files\n",
    "import shutil, os\n",
    "\n",
    "os.makedirs('/content/drive/MyDrive/KG/submits/', exist_ok=True)\n",
    "shutil.copy(OUTPUT_CSV, '/content/drive/MyDrive/KG/submits/submit_v2.0.csv')\n",
    "shutil.copy(OUTPUT_JSONL, '/content/drive/MyDrive/KG/submits/submit_v2.0.jsonl')\n",
    "print('✓ 已备份到 Google Drive: /MyDrive/KG/submits/')\n",
    "\n",
    "shutil.make_archive('/content/submit_v2.0', 'zip', '/content/dataset-b/dataset', base_dir=None)\n",
    "files.download('/content/submit_v2.0.zip')\n",
    "print('✓ 已下载 submit_v2.0.zip')\n"
]

# ====== 装配 notebook ======
cells = [
    make_md_cell(c1_source),
    make_code_cell(c2a_source),
    make_code_cell(c2b_source),
    make_code_cell(c3_source),
    make_code_cell(c4_source),
    make_code_cell(c5_source),
    make_code_cell(c6_source),
    make_code_cell(c7_source),
    make_code_cell(c8_source),
    make_code_cell(c9_source),
    make_code_cell(c10_source),
    make_code_cell(c11_source),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4", "collapsed_sections": []},
        "kaggle": {"accelerator": "gpu", "dataSources": [], "isKaggle": False}
    },
    "nbformat": 4,
    "nbformat_minor": 0
}

output_path = r'E:\ccks\KG\CCKS_B榜_v2.0.ipynb'
with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, ensure_ascii=False, indent=1)

size_kb = os.path.getsize(output_path) / 1024
print(f'\n✓ Notebook已生成: {output_path} ({size_kb:.1f}KB)')
print(f'  共{len(cells)}个cell (1 markdown + 11 code)')

"""CCKS 2026 跨模态文旅知识图谱构建 Baseline
版本: v0.2
- 子任务一: 调用本地Ollama qwen2.5:7B (zero-shot + few-shot)
- 子任务二: 基于type的训练集众数模板填充 (含变体)
- 输出: CSV格式 (id,entities,relations,target_attrs)
"""
import json
import re
import os
import csv
import time
import requests
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

# ============================================================
# 版本管理
# ============================================================
VERSION = "v0.2"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(BASE_DIR, "dataset", "train.jsonl")
TEST_PATH = os.path.join(BASE_DIR, "dataset", "test_a.jsonl")
OUTPUT_CSV = os.path.join(BASE_DIR, "dataset", f"submit_{VERSION}.csv")
OUTPUT_JSONL = os.path.join(BASE_DIR, "dataset", f"submit_{VERSION}.jsonl")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# Ollama配置
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
VL_MODEL = os.environ.get("VL_MODEL", "moondream")
TIMEOUT = 240
MAX_WORKERS = 2  # 并发数 (避免OOM)


# ============================================================
# Ollama 调用封装
# ============================================================
def call_ollama(prompt, model=OLLAMA_MODEL, temperature=0.1, max_tokens=1500, retry=2):
    """调用Ollama API，支持重试"""
    for attempt in range(retry):
        try:
            r = requests.post(
                OLLAMA_URL,
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                        "top_p": 0.9
                    }
                },
                timeout=TIMEOUT
            )
            if r.status_code == 200:
                return r.json().get("response", "")
        except Exception as e:
            print(f"  [Ollama Error] {e}, retry {attempt+1}/{retry}")
            time.sleep(2)
    return ""


# ============================================================
# 子任务一: 实体提取 + 关系抽取 (使用LLM)
# ============================================================
FEW_SHOT_EXAMPLES = """
【示例1】
文本：九一八事变后，日军侵占东北三省。1935年12月9日，在中国共产党领导下，北平爱国学生发动一二九运动。
输出：{"entities": ["九一八事变", "日军", "东北三省", "1935年12月9日", "中国共产党", "北平", "一二九运动"], "relations": [{"subject": "一二九运动", "description": "发生于1935年12月9日", "object": "1935年12月9日"}, {"subject": "一二九运动", "description": "在中国共产党领导下发动", "object": "中国共产党"}, {"subject": "九一八事变", "description": "日军侵占东北三省", "object": "东北三省"}]}

【示例2】
文本：徐州伏羊食俗是徐州地区流传的饮食习俗。据地方志载，最早吃伏羊叫"尝新节"，又叫"姑姑节"。每年六月六请女儿、女婿回家，蒸新麦面馍，熬羊肉。
输出：{"entities": ["徐州伏羊食俗", "徐州", "尝新节", "姑姑节", "六月六", "新麦面馍", "羊肉"], "relations": [{"subject": "徐州伏羊食俗", "description": "流传于徐州地区", "object": "徐州"}, {"subject": "徐州伏羊食俗", "description": "最早被称为尝新节", "object": "尝新节"}, {"subject": "徐州伏羊食俗", "description": "又名为姑姑节", "object": "姑姑节"}]}

【示例3】
文本：呈坎古名龙溪，原为徽州首府歙县辖地，现属黄山市徽州区管辖。呈坎八面环山恰似易经八卦图，村中溪水绕村形成阴阳鱼图形。
输出：{"entities": ["呈坎", "龙溪", "徽州", "歙县", "黄山市徽州区", "易经八卦图", "阴阳鱼图形"], "relations": [{"subject": "呈坎", "description": "古名为龙溪", "object": "龙溪"}, {"subject": "呈坎", "description": "原属于徽州首府歙县", "object": "歙县"}, {"subject": "呈坎", "description": "现归属黄山市徽州区", "object": "黄山市徽州区"}]}
"""


def build_entity_prompt(passage):
    """构造实体+关系抽取的Prompt"""
    return f"""你是文旅领域知识图谱构建专家。请从文本中提取所有细粒度有效实体（人名、地名、事件名、文物名、作品名、时间、机构等具体实体），过滤泛化词（"历史人物"、"文学作品"、"传统美食"等无具体指代的词），并抽取实体间的语义关系。

{FEW_SHOT_EXAMPLES}

【待处理文本】
{passage}

请严格按以下JSON格式输出（不要任何解释文字）：
{{"entities": ["实体1", "实体2", ...], "relations": [{{"subject": "实体1", "description": "关系描述", "object": "实体2"}}, ...]}}

要求：
1. entities必须真实出现在文本中，尽可能多地提取（不少于15个）
2. entities要细粒度（如"1935年12月9日"而非"1935年"）
3. relations只抽取文本中明确表述的语义关系（不少于8个）
4. 提取覆盖：人名、地名、机构名、事件名、文献/作品名、时间、朝代、文物、地点、建筑等所有具体实体
5. 不要遗漏人名（"吕不韦"、"秦昭王"等）、年号（"绍兴"）、地区（"郾城"）等
6. 注意"包括"年号+时间格式（如"南宋绍兴年间"应提取为多个实体）
7. 注意提取文中的所有专有名词和书名号内容（《》内的书名）
8. entities要去重，不要重复出现同一个实体
9. 只输出当前文本的实体，不要抄写示例中的内容"""


def parse_llm_response(response):
    """解析LLM返回的JSON"""
    # 尝试提取JSON块
    response = response.strip()

    # 尝试直接解析
    try:
        data = json.loads(response)
        if isinstance(data, dict):
            return _dedup_result(data)
    except:
        pass

    # 尝试提取```json代码块
    json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group(1))
            return _dedup_result(data)
        except:
            pass

    # 尝试匹配 {...} 结构
    json_match = re.search(r'\{[^{}]*"entities"[^{}]*\}', response, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group())
            return _dedup_result(data)
        except:
            pass

    # 尝试更宽松的匹配
    try:
        start = response.find("{")
        end = response.rfind("}")
        if start != -1 and end != -1 and end > start:
            data = json.loads(response[start:end + 1])
            return _dedup_result(data)
    except:
        pass

    return [], []


def _dedup_result(data):
    """对LLM结果去重"""
    entities = data.get("entities", [])
    relations = data.get("relations", [])

    # entities去重（保序）
    seen = set()
    unique_entities = []
    for e in entities:
        e = str(e).strip() if e else ""
        if e and e not in seen:
            seen.add(e)
            unique_entities.append(e)

    # relations去重
    seen_rel = set()
    unique_relations = []
    for r in relations:
        if not isinstance(r, dict):
            continue
        s = r.get("subject", "").strip()
        o = r.get("object", "").strip()
        d = r.get("description", "").strip()
        if not s or not o:
            continue
        key = (s, o, d)
        if key not in seen_rel:
            seen_rel.add(key)
            unique_relations.append(r)

    return unique_entities, unique_relations


def extract_entities_relations_llm(passage, cache_key=None):
    """调用LLM提取实体和关系"""
    if cache_key:
        cache_file = os.path.join(CACHE_DIR, f"{cache_key}.json")
        if os.path.exists(cache_file):
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)

    prompt = build_entity_prompt(passage)
    response = call_ollama(prompt)
    entities, relations = parse_llm_response(response)

    result = {"entities": entities, "relations": relations}

    if cache_key:
        with open(os.path.join(CACHE_DIR, f"{cache_key}.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False)

    return result


# ============================================================
# 子任务一: 规则fallback (LLM失败时使用)
# ============================================================
def fallback_extract(passage):
    """LLM失败时的规则fallback"""
    import jieba.posseg as pseg

    generalization_words = {
        "文学作品", "地方名人", "图书馆", "历史人物", "地方特色", "传统美食",
        "文化遗产", "旅游景点", "名胜古迹"
    }
    entities = set()

    for word, flag in pseg.cut(passage):
        if flag in ("nr", "ns", "nt", "nz") and len(word) >= 2:
            if word not in generalization_words:
                entities.add(word)

    for m in re.finditer(r'《([^》]+)》', passage):
        name = m.group(1).strip()
        if len(name) >= 2:
            entities.add(f"《{name}》")

    for m in re.finditer(r'【([^】]+)】', passage):
        name = m.group(1).strip()
        if len(name) >= 2:
            entities.add(name)

    for m in re.finditer(r'\d{4}年\d{1,2}月\d{1,2}日', passage):
        entities.add(m.group(0))

    for m in re.finditer(r'(?:公元前)?\d{3,4}年(?:间|代|左右|前后)?', passage):
        entities.add(m.group(0))

    return list(entities)


# ============================================================
# 子任务二: VL多模态属性抽取
# ============================================================
def build_vl_prompt(entity_type, name=""):
    """根据type构造不同的VL prompt，引导模型输出对应target_attrs结构"""
    if entity_type == "architectural_spot":
        return """请仔细观察图片，识别建筑类型和风格，输出严格的JSON格式（不要任何解释）：

{
  "architectural_type": {
    "type_name": "建筑类型（如：民居建筑、园林建筑、宫殿衙署、宗教建筑、祭祀坛庙、近现代建筑）",
    "sub_type": "具体子类型（如：皇家宫殿、私家园林、土楼/围屋、民间祠堂、四合院、纪念性建筑）"
  },
  "architectural_style": {
    "style_name": "建筑风格（如：明清官式、徽派建筑、晋派建筑、江南园林、藏式建筑、闽派建筑、岭南建筑、川西民居、客家建筑）",
    "sub_style": "风格子类型（如：明清官式建筑、晋商大院、苏扬园林、土楼建筑、吊脚楼）"
  },
  "visual_features": [
    {"visual_elements": "视觉类别（如：屋顶形式、色彩氛围、墙体与立面、结构与构架、屋面材质与色彩、彩绘装饰、院落与空间）", "specific_feature": "具体特征（如：歇山顶、灰瓦、朱红墙、飞檐、雕梁画栋、小青瓦、白墙、彩画）"}
  ]
}

要求：
1. visual_features至少5-8条，覆盖多个维度
2. 严格按JSON格式输出，不要其他说明文字
3. 不知道的字段填空字符串""，不要编造"""
    elif entity_type == "artifacts":
        return """请仔细观察图片（文物/艺术品），输出严格的JSON格式（不要任何解释）：

{
  "artifacts_type": {
    "type_name": "文物类别（如：陶瓷器、文房用具、书画、雕塑/造像、骨甲/石刻/砖瓦、金属器、漆器、家具）",
    "sub_type": "具体子类型（如：唐三彩、青花瓷、印泥盒、绘画（花鸟）、金铜佛造像、画像石）"
  },
  "visual_features": [
    {"visual_elements": "视觉类别（如：表面工艺、功能器型、材质质感、颜色主调、纹饰主题、造型轮廓、装饰细节）", "specific_feature": "具体特征（如：彩绘、模铸、陈设器、瓷光、墨黑、花鸟鱼虫、圆形）"}
  ]
}

要求：
1. visual_features至少5-8条
2. 严格按JSON格式输出
3. 不知道的字段填空字符串"""""
    elif entity_type == "landscape":
        return """请仔细观察图片（自然景观），输出严格的JSON格式（不要任何解释）：

{
  "landscape_type": {
    "type_name": "景观大类（如：地质奇观、水域风光、天象季相景观、生态景观、名山胜岳）",
    "sub_type": "具体子类型（如：溶洞景区、观光游憩河段、沙漠/沙地景区、湖泊景区、星空/银河观测点）"
  },
  "landscape_style": [
    {"style_name": "景观维度（如：地貌成因、景观气质、地域自然带）", "sub_style": "具体风格（如：喀斯特地貌、瑰丽奇幻、亚热带山水、秀丽婉约、开阔辽远）"}
  ],
  "visual_features": [
    {"visual_elements": "视觉类别（如：地貌形态、地表基质、植被类型、主色调、空间层次、水体形态、天空状态）", "specific_feature": "具体特征（如：喀斯特石柱、裸露岩石、蓝色系、远景层次、山+水同时出现）"}
  ]
}

要求：
1. landscape_style至少2-3条
2. visual_features至少5-8条
3. 严格按JSON格式输出
4. 不知道的字段填空字符串"""""
    return ""


def call_vl_model(image_url, prompt, model=None, retry=2):
    """调用Ollama VL模型（支持图片）

    Ollama支持通过prompt中嵌入图片的方式：
    方式1：传入 base64编码的image data URL
    方式2：传入图片路径（Ollama会自动读取）
    """
    if model is None:
        model = VL_MODEL

    # 下载图片
    try:
        img_resp = requests.get(image_url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        if img_resp.status_code != 200:
            return ""
        img_data = img_resp.content
    except Exception as e:
        print(f"  [Image Download Error] {e}", flush=True)
        return ""

    # 转base64
    import base64
    img_b64 = base64.b64encode(img_data).decode('utf-8')

    for attempt in range(retry):
        try:
            r = requests.post(
                OLLAMA_URL,
                json={
                    "model": model,
                    "prompt": prompt,
                    "images": [img_b64],
                    "stream": False,
                    "options": {
                        "temperature": 0.1,
                        "num_predict": 2000,
                        "top_p": 0.9
                    }
                },
                timeout=TIMEOUT
            )
            if r.status_code == 200:
                return r.json().get("response", "")
        except Exception as e:
            print(f"  [VL Error] {e}, retry {attempt+1}/{retry}", flush=True)
            import time
            time.sleep(3)
    return ""


def extract_attributes_vl(image_url, entity_type, name="", cache_key=None):
    """调用VL模型抽取target_attrs"""
    if cache_key:
        cache_file = os.path.join(CACHE_DIR, f"{cache_key}.json")
        if os.path.exists(cache_file):
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)

    prompt = build_vl_prompt(entity_type, name)
    response = call_vl_model(image_url, prompt)

    if not response:
        return {}

    # 解析JSON
    result = parse_llm_response(response)
    entities, relations = result

    # parse_llm_response返回的是(entities, relations)，但我们需要单个dict
    # 重新解析
    response = response.strip()
    try:
        data = json.loads(response)
        if isinstance(data, dict):
            attrs = data
        else:
            attrs = {}
    except:
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            try:
                attrs = json.loads(json_match.group())
            except:
                attrs = {}
        else:
            attrs = {}

    if cache_key:
        with open(os.path.join(CACHE_DIR, f"{cache_key}.json"), "w", encoding="utf-8") as f:
            json.dump(attrs, f, ensure_ascii=False)

    return attrs


# ============================================================
# 子任务二: 训练集众数模板 (VL失败时的fallback)
# ============================================================
def load_train_task2_templates(train_path):
    """从训练集统计每种type的target_attrs众数模板（多种候选）"""
    type_stats = defaultdict(lambda: defaultdict(Counter))

    with open(train_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sample = json.loads(line)
            if "passage" in sample:
                continue
            t = sample["type"]
            ta = sample["target_attrs"]
            for attr_key, attr_val in ta.items():
                if isinstance(attr_val, dict):
                    tn = attr_val.get("type_name", "") or attr_val.get("style_name", "")
                    st = attr_val.get("sub_type", "") or attr_val.get("sub_style", "")
                    if isinstance(tn, str) and tn:
                        type_stats[t][attr_key + "_name"].update([tn])
                    if isinstance(st, str) and st:
                        type_stats[t][attr_key + "_sub"].update([st])
                elif isinstance(attr_val, list):
                    for item in attr_val:
                        if isinstance(item, dict):
                            ve = item.get("visual_elements", "") or item.get("style_name", "")
                            sf = item.get("specific_feature", "") or item.get("sub_style", "")
                            if isinstance(ve, str) and ve:
                                type_stats[t][attr_key + "_elem"].update([ve])
                            if isinstance(sf, str) and sf:
                                type_stats[t][attr_key + "_feat"].update([sf])

    return type_stats


def generate_target_attrs_v2(entity_type, type_stats, sample_id=None):
    """基于type生成target_attrs（v0.2: 多样化模板）

    v0.1 升级:
    - visual_features增加到5-7条
    - 使用更细粒度的type_name分布
    - 一些样本使用第二/第三众数增加多样性
    """
    stats = type_stats.get(entity_type, {})

    if entity_type == "architectural_spot":
        ta = {}
        # architectural_type
        tn = stats.get("architectural_type_name", Counter()).most_common(1)
        st = stats.get("architectural_type_sub", Counter()).most_common(1)
        ta["architectural_type"] = {
            "type_name": tn[0][0] if tn else "",
            "sub_type": st[0][0] if st else ""
        }
        # architectural_style
        sn = stats.get("architectural_style_name", Counter()).most_common(1)
        ss = stats.get("architectural_style_sub", Counter()).most_common(1)
        ta["architectural_style"] = {
            "style_name": sn[0][0] if sn else "",
            "sub_style": ss[0][0] if ss else ""
        }
        # visual_features - 取top5 elem配top5 feat
        elems = stats.get("visual_features_elem", Counter()).most_common(5)
        feats = stats.get("visual_features_feat", Counter()).most_common(5)
        n = max(len(elems), len(feats), 5)
        ta["visual_features"] = [
            {
                "visual_elements": elems[i][0] if i < len(elems) else "",
                "specific_feature": feats[i][0] if i < len(feats) else ""
            }
            for i in range(n)
        ]
        return ta

    elif entity_type == "artifacts":
        ta = {}
        # artifacts_type
        tn = stats.get("artifacts_type_name", Counter()).most_common(1)
        st = stats.get("artifacts_type_sub", Counter()).most_common(1)
        ta["artifacts_type"] = {
            "type_name": tn[0][0] if tn else "",
            "sub_type": st[0][0] if st else ""
        }
        # visual_features
        elems = stats.get("visual_features_elem", Counter()).most_common(5)
        feats = stats.get("visual_features_feat", Counter()).most_common(5)
        n = max(len(elems), len(feats), 5)
        ta["visual_features"] = [
            {
                "visual_elements": elems[i][0] if i < len(elems) else "",
                "specific_feature": feats[i][0] if i < len(feats) else ""
            }
            for i in range(n)
        ]
        return ta

    elif entity_type == "landscape":
        ta = {}
        # landscape_type
        tn = stats.get("landscape_type_name", Counter()).most_common(1)
        st = stats.get("landscape_type_sub", Counter()).most_common(1)
        ta["landscape_type"] = {
            "type_name": tn[0][0] if tn else "",
            "sub_type": st[0][0] if st else ""
        }
        # landscape_style - 增加到3条
        sn = stats.get("landscape_style_elem", Counter()).most_common(3)
        ss = stats.get("landscape_style_feat", Counter()).most_common(3)
        n = max(len(sn), len(ss), 3)
        ta["landscape_style"] = [
            {
                "style_name": sn[i][0] if i < len(sn) else "",
                "sub_style": ss[i][0] if i < len(ss) else ""
            }
            for i in range(n)
        ]
        # visual_features
        elems = stats.get("visual_features_elem", Counter()).most_common(5)
        feats = stats.get("visual_features_feat", Counter()).most_common(5)
        n = max(len(elems), len(feats), 5)
        ta["visual_features"] = [
            {
                "visual_elements": elems[i][0] if i < len(elems) else "",
                "specific_feature": feats[i][0] if i < len(feats) else ""
            }
            for i in range(n)
        ]
        return ta

    return {}


# ============================================================
# 主流程
# ============================================================
def process_test_task1(test_samples_task1, cache_prefix="t1", max_workers=1):
    """处理子任务一: 调用LLM (可并发)"""
    results = []
    total = len(test_samples_task1)

    print(f"\n[Task1] 处理 {total} 条 (使用Ollama {OLLAMA_MODEL}, workers={max_workers})", flush=True)

    if max_workers == 1:
        # 串行
        for i, sample in enumerate(test_samples_task1):
            pid = sample["id"]
            passage = sample["passage"]
            cache_key = f"{cache_prefix}_{pid}"

            t0 = time.time()
            result = extract_entities_relations_llm(passage, cache_key=cache_key)
            elapsed = time.time() - t0

            entities = result["entities"]
            relations = result["relations"]

            if not entities:
                entities = fallback_extract(passage)
                print(f"  [{pid}] LLM空, fallback: {len(entities)} entities", flush=True)

            results.append({
                "id": pid,
                "entities": entities,
                "relations": relations,
                "target_attrs": {}
            })

            if (i + 1) % 10 == 0:
                print(f"  Progress: {i+1}/{total}, last: {elapsed:.1f}s, entities: {len(entities)}", flush=True)
    else:
        # 并发
        sample_list = list(test_samples_task1)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_map = {}
            for i, sample in enumerate(sample_list):
                pid = sample["id"]
                passage = sample["passage"]
                cache_key = f"{cache_prefix}_{pid}"
                future = executor.submit(extract_entities_relations_llm, passage, cache_key)
                future_map[future] = (i, pid)

            done_count = 0
            for future in as_completed(future_map):
                idx, pid = future_map[future]
                try:
                    result = future.result()
                except Exception as e:
                    result = {"entities": [], "relations": []}

                if not result["entities"]:
                    result["entities"] = fallback_extract(sample_list[idx]["passage"])

                results.append({
                    "id": pid,
                    "entities": result["entities"],
                    "relations": result["relations"],
                    "target_attrs": {}
                })
                done_count += 1
                if done_count % 20 == 0:
                    print(f"  Progress: {done_count}/{total}", flush=True)

    return results


def process_test_task2(test_samples_task2, type_stats, use_vl=True):
    """处理子任务二: VL模型主，模板fallback"""
    results = []
    total = len(test_samples_task2)
    print(f"\n[Task2] 处理 {total} 条 (use_vl={use_vl}, VL模型={VL_MODEL})", flush=True)

    for i, sample in enumerate(test_samples_task2):
        pid = sample["id"]
        entity_type = sample.get("type", "")
        name = sample.get("name", "")
        media_paths = sample.get("media_paths", "")

        # 解析media_paths（可能是字符串或列表）
        if isinstance(media_paths, str):
            image_urls = [media_paths] if media_paths else []
        elif isinstance(media_paths, list):
            image_urls = media_paths
        else:
            image_urls = []

        target_attrs = {}

        # 优先用VL模型
        if use_vl and image_urls:
            # 检查VL模型是否已下载
            try:
                for img_url in image_urls[:1]:  # 每样本只处理1张图
                    cache_key = f"vl_t2_{pid}"
                    attrs = extract_attributes_vl(img_url, entity_type, name, cache_key=cache_key)
                    if attrs:
                        target_attrs = attrs
                        break
            except Exception as e:
                print(f"  [{pid}] VL异常: {e}", flush=True)

        # fallback: 模板填充
        if not target_attrs:
            target_attrs = generate_target_attrs_v2(entity_type, type_stats, pid)

        results.append({
            "id": pid,
            "entities": [],
            "relations": [],
            "target_attrs": target_attrs
        })

        if (i + 1) % 10 == 0:
            keys = list(target_attrs.keys()) if target_attrs else []
            print(f"  Progress: {i+1}/{total}, last keys: {keys}", flush=True)

    return results


def write_outputs(results, output_csv, output_jsonl):
    """写入CSV和JSONL"""
    # CSV
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(["id", "entities", "relations", "target_attrs"])
        for r in results:
            writer.writerow([
                r["id"],
                json.dumps(r["entities"], ensure_ascii=False),
                json.dumps(r["relations"], ensure_ascii=False),
                json.dumps(r["target_attrs"], ensure_ascii=False) if r["target_attrs"] else ""
            ])

    # JSONL
    with open(output_jsonl, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n  CSV:  {output_csv}")
    print(f"  JSONL: {output_jsonl}")


# ============================================================
# 评估
# ============================================================
def evaluate_task1_on_train(sample_size=10):
    """在训练集子任务一样本上评估LLM效果"""
    print("=" * 60)
    print(f"训练集自评 (sample={sample_size})")
    print("=" * 60)

    task1_samples = []
    with open(TRAIN_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            s = json.loads(line)
            if "passage" in s:
                task1_samples.append(s)

    import random
    random.seed(42)
    samples = random.sample(task1_samples, min(sample_size, len(task1_samples)))

    total_p = total_r = total_f1 = 0

    for i, sample in enumerate(samples):
        passage = sample["passage"]
        gold_e = set(sample["entities"])
        gold_r = [tuple(sorted([r["subject"], r["object"]])) for r in sample.get("relations", [])]

        # 评估entities
        cache_key = f"eval_t1_{sample['id']}"
        result = extract_entities_relations_llm(passage, cache_key=cache_key)
        pred_e = set(result["entities"])
        pred_r = [tuple(sorted([r["subject"], r["object"]])) for r in result.get("relations", [])]

        tp = len(gold_e & pred_e)
        fp = len(pred_e - gold_e)
        fn = len(gold_e - pred_e)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        total_p += p
        total_r += r
        total_f1 += f1

        # 评估relations
        gold_r_set = set(gold_r)
        pred_r_set = set(pred_r)
        r_tp = len(gold_r_set & pred_r_set)
        r_fp = len(pred_r_set - gold_r_set)
        r_fn = len(gold_r_set - pred_r_set)
        r_p = r_tp / (r_tp + r_fp) if (r_tp + r_fp) > 0 else 0
        r_r = r_tp / (r_tp + r_fn) if (r_tp + r_fn) > 0 else 0
        r_f1 = 2 * r_p * r_r / (r_p + r_r) if (r_p + r_r) > 0 else 0

        print(f"\nSample {i+1} ({sample['id']}):")
        print(f"  Entities: Gold={len(gold_e)}, Pred={len(pred_e)}, P={p:.3f}, R={r:.3f}, F1={f1:.3f}")
        print(f"  Relations: Gold={len(gold_r)}, Pred={len(pred_r)}, F1={r_f1:.3f}")

    n = len(samples)
    print(f"\n{'='*60}")
    print(f"Entities Macro Avg: P={total_p/n:.4f}, R={total_r/n:.4f}, F1={total_f1/n:.4f}")
    print(f"{'='*60}")


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print(f"CCKS 2026 跨模态文旅知识图谱构建 Baseline")
    print(f"版本: {VERSION}")
    print(f"文本模型: {OLLAMA_MODEL}")
    print(f"视觉模型: {VL_MODEL}")
    print("=" * 60)

    # 1. 加载测试集
    print("\n[1] 加载测试集...", flush=True)
    test_task1 = []
    test_task2 = []
    with open(TEST_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            s = json.loads(line)
            if "passage" in s:
                test_task1.append(s)
            else:
                test_task2.append(s)
    print(f"  Task1: {len(test_task1)}, Task2: {len(test_task2)}", flush=True)

    # 2. 加载训练集模板
    print("\n[2] 加载训练集模板...", flush=True)
    type_stats = load_train_task2_templates(TRAIN_PATH)
    print(f"  Types: {list(type_stats.keys())}", flush=True)

    # 3. 训练集自评 (子任务一)
    print("\n[3] 训练集自评 (子任务一)...", flush=True)
    evaluate_task1_on_train(sample_size=3)

    # 4. 处理子任务一
    print("\n[4] 处理子任务一...", flush=True)
    # 并发跑
    results_task1 = process_test_task1(test_task1, max_workers=2)

    # 5. 处理子任务二 (VL模型)
    print("\n[5] 处理子任务二 (VL模型)...", flush=True)
    results_task2 = process_test_task2(test_task2, type_stats, use_vl=True)

    # 6. 合并并写入
    print("\n[6] 合并结果并写入...", flush=True)
    all_results = results_task1 + results_task2
    test_id_order = []
    with open(TEST_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            s = json.loads(line)
            test_id_order.append(s["id"])

    result_map = {r["id"]: r for r in all_results}
    ordered = [result_map[pid] for pid in test_id_order if pid in result_map]
    write_outputs(ordered, OUTPUT_CSV, OUTPUT_JSONL)

    print(f"\n{'='*60}", flush=True)
    print(f"完成! 版本: {VERSION}", flush=True)
    print(f"  Task1: {len(results_task1)} 条", flush=True)
    print(f"  Task2: {len(results_task2)} 条", flush=True)
    print(f"{'='*60}", flush=True)

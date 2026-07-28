"""上传 VL 脚本到 AutoDL 并远程执行"""
import paramiko
import os

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

SCRIPT_CONTENT = r'''"""AutoDL: VL 中文 target_attrs 抽取 + 合并提交
用 Qwen2.5-VL-7B 处理 202 条图片条目，输出中文 target_attrs
然后与 submit_bert.jsonl (passage 结果) 合并
"""
import os, sys, json, re, time, csv
import torch
from PIL import Image
from collections import Counter, defaultdict
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

BASE = "/root/autodl-tmp/ccks"
TEST_PATH = os.path.join(BASE, "dataset/test_b.jsonl")
SUBMIT_PATH = os.path.join(BASE, "output/submit_bert.jsonl")
MODEL_PATH = "/root/autodl-tmp/models/qwen/Qwen2.5-VL-7B-Instruct"
IMAGES_DIR = os.path.join(BASE, "images/")
CACHE_DIR = os.path.join(BASE, "output/vl_cache_v4")
OUTPUT_JSONL = os.path.join(BASE, "output/submit_bert_vl_v4.jsonl")
OUTPUT_CSV = os.path.join(BASE, "output/submit_bert_vl.csv")
os.makedirs(CACHE_DIR, exist_ok=True)

# ========== 中文 Prompt（优化版 v2 + 负提示）==========
# 通用负提示词（三条prompt共享）：
# ① 禁止输出选项描述文字，只输出具体值
# ② 禁止抽象形容词（各类型有独立禁令列表）
# ③ 禁止空字段/未知/不确定，不知道的填空字符串""
# ④ 禁止重复内容
# ⑤ 禁止自创字段名，严格按照给定JSON结构

PROMPT_ARCH = """请仔细观察这张中国建筑图片。只输出JSON，不要任何说明文字。

{
  "architectural_type": {
    "type_name": "从以下选: 民居建筑/园囿建筑/宫殿衙署/宗教建筑/祭祀坛庙/近现代建筑/陵墓建筑/商业会馆/教育书院",
    "sub_type": "按type_name选对应子类型：
      民居建筑→四合院/土楼/围屋/窑洞/天井院/一颗印；
      园囿建筑→私家园林/皇家园林/寺观园林；
      宫殿衙署→皇家宫殿/官署/府邸；
      宗教建筑→佛寺/佛塔/道观/经堂/清真寺；
      祭祀坛庙→坛庙/祠堂/宗祠；
      近现代建筑→纪念性建筑/革命旧址/使馆建筑；
      陵墓建筑→陵墓/墓葬；
      商业会馆→会馆/商铺；
      教育书院→书院/学堂"
  },
  "architectural_style": {
    "style_name": "从以下选: 徽派建筑/晋派建筑/江南园林/藏式建筑/闽派建筑/岭南建筑/川西民居/客家建筑/明清官式/现代建筑/京派建筑",
    "sub_style": "子风格，如: 徽州三雕/晋商大院/苏扬园林/土楼建筑/吊脚楼/四合院规制/干栏式/碉楼/窑洞式"
  },
  "visual_features": [
    {"visual_elements": "屋顶形式/墙体与立面/门窗装饰/色彩氛围/结构构架/屋面材质/院落空间/彩绘装饰", "specific_feature": "具体可观察特征，如: 歇山顶/马头墙/白墙黑瓦/飞檐/斗拱/彩画/琉璃瓦/青砖/栏杆/台基"},
    ...至少10条
  ]
}

【负提示 - 必须遵守】
✗ 禁止输出"从以下选:"之类的选项描述文字，type_name/style_name只写具体值
✗ 禁止抽象形容词：细腻、精致、典雅、雄浑、壮丽、古朴、端庄、考究、别致、华美、古色古香
✗ 禁止不确定表述：等、...、未知、不详、不确定
✗ 禁止重复：visual_features中每条specific_feature不重复
✗ 禁止自创字段：严格按照给定的JSON结构，不增减字段
✗ 禁止编造：看不清楚的特征不要写，不知道的子类型填空字符串""
✗ architectural_style必须用dict格式，不用list"""

PROMPT_ART = """请仔细观察这张中国文物图片。只输出JSON，不要任何说明文字。

{
  "artifacts_type": {
    "type_name": "从以下选: 陶瓷器/文房用具/书画/雕塑造像/甲骨石刻砖瓦/金属器/漆器/家具/玉石器/织绣/古籍碑帖/珠宝首饰/玺印符牌/青铜器/金银器/珐琅器/乐器法器",
    "sub_type": "按type_name选对应子类型：
      陶瓷器→青花瓷/唐三彩/紫砂/白瓷/青瓷/粉彩/青白瓷；
      文房用具→印泥盒/笔筒/砚台/笔洗/镇纸/墨床；
      书画→绘画/书法/册页/手卷/扇面；
      雕塑造像→佛造像/铜像/石雕/木雕/泥塑；
      甲骨石刻砖瓦→画像石/碑刻/瓦当/墓志；
      金属器→铜镜/铜壶/铜灯/铜洗；
      漆器→漆盒/漆盘/漆屏风/漆奁；
      家具→圈椅/架子床/屏风/案桌/箱柜；
      玉石器→玉璧/玉琮/玉佩/玉环；
      织绣→刺绣/缂丝/织锦；
      古籍碑帖→拓片/古籍/法帖；
      珠宝首饰→项链/头饰/手镯/戒指；
      玺印符牌→官印/私印/符节；
      青铜器→青铜鼎/青铜尊/青铜爵；
      金银器→金碗/银壶/金簪；
      珐琅器→景泰蓝/画珐琅；
      乐器法器→编钟/铜鼓/法螺"
  },
  "visual_features": [
    {"visual_elements": "表面工艺/功能器型/材质质感/颜色主调/纹饰主题/造型轮廓/装饰细节", "specific_feature": "具体可观察特征，如: 彩绘/浮雕/模铸/圆形/方形/瓷光/墨黑/青绿/花鸟纹/回纹/釉面/鎏金/朱砂"},
    ...至少10条
  ]
}

【负提示 - 必须遵守】
✗ 禁止输出"从以下选:"之类的选项描述文字，type_name只写具体值
✗ 禁止抽象形容词：细腻、精致、典雅、别致、端庄、考究、华美、古拙、精巧、玲珑
✗ 禁止不确定表述：等、...、未知、不详、不确定
✗ 禁止重复：visual_features中每条specific_feature不重复
✗ 禁止自创字段：严格按照给定JSON结构，不增减字段
✗ 禁止编造：看不清楚的特征不要写，不知道的子类型填空字符串""
✗ 禁止跨类别：陶瓷器下不要写青铜器/金属器的子类型"""

PROMPT_LAND = """请仔细观察这张自然景观图片。只输出JSON，不要任何说明文字。

{
  "landscape_type": {
    "type_name": "从以下选: 地质奇观/水域风光/名胜景区/生态景观/名山胜岳/天象季相景观",
    "sub_type": "按type_name选对应子类型：
      地质奇观→喀斯特溶洞/丹霞地貌/石林/雅丹地貌/冰川/火山/峡谷；
      水域风光→观光游憩河段/湖泊景区/瀑布群/泉/海滩/溪流；
      名胜景区→风景名胜区/森林公园/自然保护区；
      生态景观→梯田/草原/森林/湿地/茶园/竹林；
      名山胜岳→名山/高山/奇峰；
      天象季相景观→云海/日出/晚霞/雾凇/雪景"
  },
  "landscape_style": [
    {"style_name": "地貌成因", "sub_style": "如: 喀斯特地貌/峡谷地貌/丹霞地貌/冰川地貌"},
    {"style_name": "景观气质", "sub_style": "如: 雄奇壮观/秀丽婉约/开阔辽远/幽深静谧/险峻陡峭"},
    ...至少2条
  ],
  "visual_features": [
    {"visual_elements": "地貌形态/地表基质/植被类型/主色调/空间层次/水体形态/天空状态", "specific_feature": "具体可观察特征，如: 层叠梯田/裸露岩石/碧绿湖面/瀑布群/多级跌落/云海/雪山/霞光/翠绿/碧蓝"},
    ...至少10条
  ]
}

【负提示 - 必须遵守】
✗ 禁止输出"从以下选:"之类的选项描述文字，type_name只写具体值
✗ 禁止抽象形容词：旖旎、壮丽、优美、壮观、迷人、秀美、瑰丽、绚丽、璀璨
✗ 禁止不确定表述：等、...、未知、不详、不确定
✗ 禁止重复：visual_features中每条specific_feature不重复
✗ 禁止自创字段：严格按照给定JSON结构，不增减字段
✗ 禁止编造：看不清楚的特征不要写，不知道的子类型填空字符串""
✗ landscape_style必须用list of dict格式，不用string"""

PROMPTS = {
    "architectural_spot": PROMPT_ARCH,
    "artifacts": PROMPT_ART,
    "landscape": PROMPT_LAND,
}

# ========== VL 输出后处理黑名单 ==========
VL_BLACKLIST_FEATURES = [
    # 抽象形容词
    '细腻', '精致', '典雅', '雄浑', '壮丽', '古朴', '端庄', '考究',
    '别致', '华美', '古色古香', '玲珑', '精巧', '古拙',
    '旖旎', '优美', '壮观', '迷人', '秀美', '瑰丽', '绚丽', '璀璨',
    # 空值/不确定
    '未知', '不详', '不确定', '无', 'etc', '等',
    # 超泛化
    '颜色鲜艳', '造型独特', '做工精细', '历史悠久', '形态各异',
]

def post_process_vl(attrs, entity_type):
    """后处理：清理VL输出中的违规内容"""
    if not attrs or not isinstance(attrs, dict):
        return {}

    # 1. 修正格式：如果 type 字段是平铺字符串，转为嵌套 dict
    type_keys = ['architectural_type', 'artifacts_type', 'landscape_type']
    for key in type_keys:
        if key in attrs:
            if isinstance(attrs[key], str):
                # 平铺格式 -> 嵌套 dict
                attrs[key] = {
                    "type_name": attrs[key],
                    "sub_type": ""
                }
            elif isinstance(attrs[key], dict):
                # 清理 type_name（防止模型输出了"从以下选:"之类的描述）
                tn = attrs[key].get('type_name', '')
                if '从以下选' in tn or '如:' in tn or len(tn) > 20:
                    attrs[key]['type_name'] = ''
    
    # 1.5 检查 type_name 是否来自 gold 列表（防止模型把 sub_type 当成 type_name）
    # gold 合法的 type_name 列表
    GOLD_TYPENAMES = {
        '民居建筑', '园囿建筑', '宫殿衙署', '宗教建筑', '祭祀坛庙', '近现代建筑', '陵墓建筑', '商业会馆', '教育书院',
        '陶瓷器', '文房用具', '书画', '雕塑造像', '甲骨石刻砖瓦', '金属器', '漆器', '家具', '玉石器', '织绣',
        '古籍碑帖', '珠宝首饰', '玺印符牌', '青铜器', '金银器', '珐琅器', '乐器法器',
        '地质奇观', '水域风光', '名胜景区', '生态景观', '名山胜岳', '天象季相景观',
    }
    for key in type_keys:
        if key in attrs and isinstance(attrs[key], dict):
            tn = attrs[key].get('type_name', '')
            if tn and tn not in GOLD_TYPENAMES:
                # 可能的子类型 -> 移到 sub_type，清空 type_name
                valid_subtypes = {'四合院', '土楼', '围屋', '窑洞', '天井院', '一颗印',
                    '私家园林', '皇家园林', '寺观园林',
                    '皇家宫殿', '官署', '府邸',
                    '佛寺', '佛塔', '道观', '经堂', '清真寺',
                    '坛庙', '祠堂', '宗祠',
                    '纪念性建筑', '革命旧址', '使馆建筑',
                    '陵墓', '墓葬',
                    '会馆', '商铺',
                    '书院', '学堂',
                    '喀斯特溶洞', '丹霞地貌', '石林', '雅丹地貌', '冰川', '火山', '峡谷',
                    '观光游憩河段', '湖泊景区', '瀑布群', '泉', '海滩', '溪流',
                    '风景名胜区', '森林公园', '自然保护区',
                    '梯田', '草原', '森林', '湿地', '茶园', '竹林',
                    '名山', '高山', '奇峰',
                    '云海', '日出', '晚霞', '雾凇', '雪景',
                    '印泥盒', '笔筒', '砚台', '笔洗', '镇纸', '墨床',
                    '绘画', '书法', '册页', '手卷', '扇面',
                    '佛造像', '铜像', '石雕', '木雕', '泥塑',
                    '画像石', '碑刻', '瓦当', '墓志',
                    '铜镜', '铜壶', '铜灯', '铜洗',
                    '漆盒', '漆盘', '漆屏风', '漆奁',
                    '圈椅', '架子床', '屏风', '案桌', '箱柜',
                    '玉璧', '玉琮', '玉佩', '玉环',
                    '刺绣', '缂丝', '织锦',
                    '拓片', '古籍', '法帖',
                    '项链', '头饰', '手镯', '戒指',
                    '官印', '私印', '符节',
                    '青铜鼎', '青铜尊', '青铜爵',
                    '金碗', '银壶', '金簪',
                    '景泰蓝', '画珐琅',
                    '编钟', '铜鼓', '法螺'}
                if tn in valid_subtypes:
                    attrs[key]['sub_type'] = tn
                    attrs[key]['type_name'] = ''

    # 2. 清理 visual_features
    vf = attrs.get('visual_features', [])
    if isinstance(vf, list):
        cleaned = []
        seen_features = set()
        for item in vf:
            if not isinstance(item, dict):
                continue
            sf = item.get('specific_feature', '')
            # 黑名单过滤
            if any(bad in sf for bad in VL_BLACKLIST_FEATURES):
                continue
            # 空值过滤
            if not sf or sf in ('', ' '):
                continue
            # 重复过滤
            if sf in seen_features:
                continue
            seen_features.add(sf)
            cleaned.append(item)
        attrs['visual_features'] = cleaned

    # 3. 确保格式正确
    # architectural_style 必须是 dict
    if 'architectural_style' in attrs:
        if isinstance(attrs['architectural_style'], list):
            if len(attrs['architectural_style']) > 0:
                attrs['architectural_style'] = attrs['architectural_style'][0]
            else:
                del attrs['architectural_style']
        if isinstance(attrs['architectural_style'], str):
            attrs['architectural_style'] = {'style_name': attrs['architectural_style'], 'sub_style': ''}

    # landscape_style 必须是 list of dict
    if 'landscape_style' in attrs:
        if isinstance(attrs['landscape_style'], str):
            attrs['landscape_style'] = [{'style_name': attrs['landscape_style'], 'sub_style': ''}]
        elif isinstance(attrs['landscape_style'], dict):
            attrs['landscape_style'] = [attrs['landscape_style']]
        elif isinstance(attrs['landscape_style'], list):
            # 确保list里的每个元素都是dict
            attrs['landscape_style'] = [
                item if isinstance(item, dict) else {'style_name': str(item), 'sub_style': ''}
                for item in attrs['landscape_style']
            ]

    return attrs

def parse_json(response):
    if not response: return {}
    response = response.strip()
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

def call_vl(processor, model, image_path, entity_type):
    if entity_type not in PROMPTS:
        return {}
    prompt = PROMPTS[entity_type]
    if not os.path.exists(image_path):
        print(f"    [SKIP] 图片不存在: {image_path}", flush=True)
        return {}
    try:
        image = Image.open(image_path).convert("RGB")
        max_size = 448
        if max(image.size) > max_size:
            ratio = max_size / max(image.size)
            new_size = (int(image.size[0]*ratio), int(image.size[1]*ratio))
            image = image.resize(new_size, Image.LANCZOS)
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt}
            ]
        }]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs, max_new_tokens=800,
                do_sample=False, temperature=1.0
            )
        gen_ids = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        out = processor.batch_decode(gen_ids, skip_special_tokens=True)[0] or ""
        result = parse_json(out)
        if result:
            result = post_process_vl(result, entity_type)
            return result
        print(f"    [PARSE FAIL] {out[:100]}", flush=True)
    except Exception as e:
        print(f"    [ERR] {e}", flush=True)
    return {}

def load_type_stats():
    type_stats = defaultdict(lambda: defaultdict(list))
    train_path = os.path.join(BASE, "dataset/train.jsonl")
    with open(train_path, 'r', encoding='utf-8') as f:
        for line in f:
            s = json.loads(line.strip())
            if not s or 'passage' in s: continue
            ta = s.get('target_attrs', {})
            for k, v in ta.items():
                if isinstance(v, dict):
                    for fk in ['type_name','sub_type','style_name','sub_style']:
                        if v.get(fk): type_stats[s['type']][f'{k}_{fk}'].append(v[fk])
                elif isinstance(v, list):
                    for it in v:
                        if isinstance(it, dict):
                            for fk in ['visual_elements','specific_feature','style_name','sub_style']:
                                if it.get(fk): type_stats[s['type']][f'{k}_{fk}'].append(it[fk])
    return type_stats

def template_fallback(entity_type, type_stats):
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
            "architectural_type": {"type_name": Counter(type_names).most_common(1)[0][0] if type_names else "", "sub_type": Counter(sub_types).most_common(1)[0][0] if sub_types else ""},
            "architectural_style": {"style_name": Counter(style_names).most_common(1)[0][0] if style_names else "", "sub_style": Counter(sub_styles).most_common(1)[0][0] if sub_styles else ""},
            "visual_features": [{"visual_elements": elems[i] if i < len(elems) else "", "specific_feature": feats[i] if i < len(feats) else ""} for i in range(max(len(elems), len(feats), 5))]
        }
    elif entity_type == "artifacts":
        type_names = stats.get("artifacts_type_type_name", [])
        sub_types = stats.get("artifacts_type_sub_type", [])
        elems = stats.get("visual_features_visual_elements", [])
        feats = stats.get("visual_features_specific_feature", [])
        result = {
            "artifacts_type": {"type_name": Counter(type_names).most_common(1)[0][0] if type_names else "", "sub_type": Counter(sub_types).most_common(1)[0][0] if sub_types else ""},
            "visual_features": [{"visual_elements": elems[i] if i < len(elems) else "", "specific_feature": feats[i] if i < len(feats) else ""} for i in range(max(len(elems), len(feats), 5))]
        }
    elif entity_type == "landscape":
        type_names = stats.get("landscape_type_type_name", [])
        sub_types = stats.get("landscape_type_sub_type", [])
        sn = stats.get("landscape_style_style_name", [])
        ss = stats.get("landscape_style_sub_style", [])
        elems = stats.get("visual_features_visual_elements", [])
        feats = stats.get("visual_features_specific_feature", [])
        result = {
            "landscape_type": {"type_name": Counter(type_names).most_common(1)[0][0] if type_names else "", "sub_type": Counter(sub_types).most_common(1)[0][0] if sub_types else ""},
            "landscape_style": [{"style_name": sn[i] if i < len(sn) else "", "sub_style": ss[i] if i < len(ss) else ""} for i in range(3)],
            "visual_features": [{"visual_elements": elems[i] if i < len(elems) else "", "specific_feature": feats[i] if i < len(feats) else ""} for i in range(max(len(elems), len(feats), 5))]
        }
    return result

def main():
    print("="*60, flush=True)
    print("CCKS VL: 中文 target_attrs 抽取 + 合并提交", flush=True)
    print("="*60, flush=True)

    # 加载模型
    print(f"\n[1] 加载模型: {MODEL_PATH}", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_PATH, torch_dtype=torch.float16,
        device_map="auto", trust_remote_code=True
    )
    print(f"  设备: {model.device}", flush=True)

    # 读测试集
    print(f"\n[2] 读取测试集...", flush=True)
    all_test = []
    with open(TEST_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            d = json.loads(line.strip())
            if d: all_test.append(d)
    img_entries = [d for d in all_test if 'passage' not in d]
    print(f"  总计 {len(all_test)} 条, 图片 {len(img_entries)} 条", flush=True)

    # 加载模板
    print(f"\n[3] 加载训练集模板 (fallback用)...", flush=True)
    type_stats = load_type_stats()

    # 处理图片
    print(f"\n[4] 处理 {len(img_entries)} 张图片...", flush=True)
    vl_results = {}
    t_start = time.time()
    for i, entry in enumerate(img_entries):
        pid = entry['id']
        entity_type = entry.get('type', '')
        cache_file = os.path.join(CACHE_DIR, f"{pid}.json")

        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    attrs = json.load(f)
                if attrs:
                    vl_results[pid] = attrs
                    if (i+1) % 20 == 0:
                        print(f"  [{i+1}/{len(img_entries)}] {pid} (cached)", flush=True)
                    continue
            except: pass

        # 找本地图片
        mp = entry.get('media_paths', '')
        img_url = mp if isinstance(mp, str) else (mp[0] if mp else '')
        img_name = os.path.basename(img_url) if img_url else f"{pid}.jpg"
        img_path = os.path.join(IMAGES_DIR, img_name)
        # 尝试常见扩展名
        if not os.path.exists(img_path):
            for ext in ['.jpg', '.png', '.jpeg', '.JPG', '.PNG']:
                test_path = os.path.join(IMAGES_DIR, f"{pid}{ext}")
                if os.path.exists(test_path):
                    img_path = test_path
                    break

        t0 = time.time()
        attrs = call_vl(processor, model, img_path, entity_type)
        elapsed = time.time() - t0

        if not attrs:
            attrs = template_fallback(entity_type, type_stats)
            print(f"  [{i+1}/{len(img_entries)}] {pid} type={entity_type} VL={elapsed:.0f}s (fallback)", flush=True)
        else:
            print(f"  [{i+1}/{len(img_entries)}] {pid} type={entity_type} VL={elapsed:.0f}s ok", flush=True)

        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(attrs, f, ensure_ascii=False)
        vl_results[pid] = attrs

    total_time = time.time() - t_start
    ok = sum(1 for v in vl_results.values() if v)
    print(f"\n[VL完成] {ok}/{len(img_entries)} 有内容, {total_time:.0f}s (avg {total_time/len(img_entries):.0f}s/img)", flush=True)

    # 合并提交
    print(f"\n[5] 合并提交文件...", flush=True)
    submit_map = {}
    with open(SUBMIT_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            d = json.loads(line.strip())
            if d: submit_map[d['id']] = d

    output = []
    passage_rels = 0
    img_ok = 0
    for d in all_test:
        pid = d['id']
        if 'passage' in d:
            item = submit_map.get(pid, {'id': pid, 'entities': [], 'relations': [], 'target_attrs': {}})
            passage_rels += len(item.get('relations', []))
        else:
            attrs = vl_results.get(pid, {})
            if attrs: img_ok += 1
            item = {'id': pid, 'entities': [], 'relations': [], 'target_attrs': attrs}
        output.append(item)

    with open(OUTPUT_JSONL, 'w', encoding='utf-8') as f:
        for item in output:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    with open(OUTPUT_CSV, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'entities', 'relations', 'target_attrs'])
        for item in output:
            writer.writerow([
                item['id'],
                json.dumps(item.get('entities', []), ensure_ascii=False),
                json.dumps(item.get('relations', []), ensure_ascii=False),
                json.dumps(item.get('target_attrs', {}), ensure_ascii=False) if item.get('target_attrs') else ''
            ])

    jsonl_size = os.path.getsize(OUTPUT_JSONL) // 1024
    print(f"\n{'='*60}")
    print(f"[完成] JSONL: {OUTPUT_JSONL} ({jsonl_size}KB)")
    print(f"[完成] CSV:  {OUTPUT_CSV}")
    print(f"[统计] passage: 200 条, {passage_rels} 关系")
    print(f"[统计] 图片: {len(img_entries)} 条, 有属性: {img_ok}/{len(img_entries)}")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()
'''

def upload_and_run():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    print(f"连接 {HOST}:{PORT} ...", flush=True)
    client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)
    print("已连接!", flush=True)
    
    # SFTP 上传
    sftp = client.open_sftp()
    remote_path = "/root/autodl-tmp/ccks/run_vl_v4_autodl.py"
    print(f"上传脚本到 {remote_path} ...", flush=True)
    with sftp.open(remote_path, 'w') as f:
        f.write(SCRIPT_CONTENT)
    sftp.close()
    print("上传完成!", flush=True)
    
    # 远程执行
    print("\n开始远程执行...", flush=True)
    cmd = (
        "cd /root/autodl-tmp/ccks && "
        "/root/miniconda3/bin/python run_vl_v4_autodl.py 2>&1"
    )
    stdin, stdout, stderr = client.exec_command(cmd, timeout=7200)  # 2小时 timeout
    exit_code = stdout.channel.recv_exit_status()
    out = stdout.read().decode('utf-8', errors='replace')
    err = stderr.read().decode('utf-8', errors='replace')
    
    if out:
        print(out[-3000:], flush=True)  # 只显示最后3000字符
    if err:
        print(f"[STDERR] {err[-1000:]}", flush=True)
    print(f"\n[Exit code: {exit_code}]", flush=True)
    
    client.close()

if __name__ == '__main__':
    upload_and_run()

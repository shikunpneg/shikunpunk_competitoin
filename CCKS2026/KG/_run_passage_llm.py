"""用 Qwen2.5-7B-Instruct 提取 passage 实体和关系 (v3)
改进:
1. 显式句法分析步骤 — 先找主谓宾再提取
2. 谓语类型分类表 — 7类关系谓词
3. 密度指导 — 期望关系数量
4. 实体消歧 — 全称/简称/指代消解/去重
5. 黑名单过滤 — 后处理剔除泛化词
6. JSON截断修复 — 自动补全括号
"""
import json
import os
import re
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "/root/autodl-tmp/ccks"
MODEL_PATH = "/root/autodl-tmp/models/qwen/Qwen2.5-7B-Instruct/"
TEST_PATH = f"{BASE}/dataset/test_b.jsonl"
OUTPUT_JSONL = f"{BASE}/output/submit_passage_llm.jsonl"
OUTPUT_LOG = f"{BASE}/output/run_passage_llm.log"
CHECKPOINT = f"{BASE}/output/llm_checkpoint.jsonl"

MAX_NEW_TOKENS = 4096
BATCH_SIZE = 1
DEVICE = "cuda"

log_file = open(OUTPUT_LOG, 'w', encoding='utf-8')
def log(msg):
    print(msg, flush=True)
    log_file.write(msg + '\n')
    log_file.flush()

log("=" * 60)
log("Qwen2.5-7B-Instruct Passage Extraction v3")
log("=" * 60)

# ===== 加载模型 =====
log(f"\n[1] 加载模型: {MODEL_PATH}")
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
)
log(f"  模型加载完成! ({time.time()-t0:.1f}s) 设备: {model.device}")

# ===== 负面实体黑名单（后处理用）=====
GENERIC_BLACKLIST = {
    # 地点泛化
    '景区', '景点', '风景区', '旅游区', '度假区',
    '大门', '入口', '出口', '正门', '广场', '中心', '步行街',
    '遗址', '旧址', '故居', '原址', '古迹',
    # 修饰泛化
    '著名', '知名', '特色', '特点', '特征', '特性',
    '悠久', '古老', '典型', '代表性',
    '主要', '重要', '核心', '基本', '关键',
    '唯一', '最大', '最小', '最早', '最后',
    '独特', '出众', '非凡', '卓越',
    # 分类泛化
    '之一', '等地', '等等', '一类', '一种', '一个', '一些', '许多',
    '各种', '不同', '相关', '其他', '其余',
    '部分', '方面', '领域', '范围', '类型', '种类', '形式', '方式',
    # 动作泛化
    '保护', '建设', '开发', '管理', '发展', '修复', '重建', '维护',
    '旅游', '观光', '游览', '参观', '访问', '考察', '出行',
    # 描述泛化
    '文化', '历史', '传统', '民俗', '风俗', '习惯',
    '文物', '遗产', '风景', '风光', '景色', '景观',
    '艺术', '文学', '科学', '技术',
    '建筑', '结构', '设施', '设备', '工具', '物品', '东西',
    '地方', '地区', '区域', '地带', '场所', '场地', '地点',
    # 元描述
    '段落', '上文', '本文', '文中', '原文',
    '内容', '信息', '描述', '答案', '问题',
    '风格', '样式', '工艺', '材料',
}

# ===== Prompt =====
PROMPT_TPL = """你是文旅知识图谱构建专家。从段落中提取实体和关系，只输出JSON。

【实体提取】
实体 = 段落中具体指代某事物/地点/人物/概念的唯一名称。

▸ 识别参考：
  地名→以 省/市/县/镇/乡/州/郡/府 结尾  如：安徽省、黄山市
  景点→以 村/园/山/湖/河/塔/桥/楼/寺/庙/馆/宫/殿 结尾  如：宏村、拙政园
  建筑→以 楼/阁/亭/堂/殿/院/府/祠/塔/廊/榭/桥/堤 结尾  如：滕王阁、太和殿
  文物→以 镜/瓷/瓶/鼎/玉/俑/碑/帖/画/剑/币 结尾  如：铜镜、青花瓷
  人物→含 帝/王/皇/将/氏，或知名人名  如：康熙帝、苏轼
  时间→含 朝/代/时期/纪年/年，或数字年份  如：明朝、1937年
  概念→含 文化/艺术/风俗/传统/非遗/思想/学说  如：徽派建筑
  事件→含 事变/战争/战役/起义/运动/会议  如：西安事变

▸ 禁止提取（通用词黑名单）：
  地点泛化：景区、景点、大门、广场、中心、步行街
  修饰泛化：著名、特色、悠久、典型、主要、重要
  分类泛化：之一、等地、部分、方面、方式、形式
  动作泛化：保护、建设、开发、旅游、观光、游览
  描述泛化：文化、历史、传统、文物、遗产、风景

▸ 消歧：全称简称取最常见形式（黄山而非黄山风景名胜区）；代词不取；同名去重

【关系提取】
关系 = 两实体之间的语义关联，用短谓词(2-8字)描述。

▸ 谓语分类（覆盖90%关系）：
  ① 处所：位于、坐落于、地处、在、建于
  ② 判断：是、属于、为、即、简称
  ③ 时间：始建于、创建于、起源于、始于、成立于
  ④ 领属：有、拥有、包含、包括、分为
  ⑤ 因果：导致、引发、产生、促成
  ⑥ 参与：领导、发起、参与、组织、指挥、创作
  ⑦ 关联：代表、象征、体现、反映、记载、被称为

▸ 提示：
  • 提取所有有文本证据的关系，宁多勿少
  • 主语和宾语必须来自实体列表
  • 谓语用上面分类表中的短词，不要抄原文长句
  • 密度参考：此类段落平均10-15个实体、8-12个关系

【示例】
段落：拙政园位于江苏省苏州市，始建于明正德初年，是江南古典园林的代表。
{"entities": ["拙政园", "江苏省", "苏州市", "明正德初年", "江南古典园林"],
 "relations": [
   {"subject": "拙政园", "description": "位于", "object": "江苏省"},
   {"subject": "拙政园", "description": "位于", "object": "苏州市"},
   {"subject": "拙政园", "description": "始建于", "object": "明正德初年"},
   {"subject": "拙政园", "description": "是", "object": "江南古典园林"}
 ]}

段落：莫高窟因战乱受损，壁画遭到严重破坏。
{"entities": ["莫高窟", "战乱", "壁画"],
 "relations": [
   {"subject": "战乱", "description": "导致", "object": "壁画"},
   {"subject": "壁画", "description": "位于", "object": "莫高窟"}
 ]}

只输出JSON对象，不要任何其他文字。

段落：{passage}
"""

def extract_json(text):
    """从模型输出中提取JSON，含截断修复"""
    text = re.sub(r'```(?:json)?\s*', '', text)
    text = text.strip()
    
    # 尝试直接解析
    start = text.find('{')
    end = text.rfind('}')
    
    if start == -1 or end == -1 or end <= start:
        return None
    
    json_str = text[start:end+1]
    
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        pass
    
    # 截断修复：自动补全缺失的括号
    fixed = json_str
    # 补全数组
    if fixed.count('[') > fixed.count(']'):
        fixed += ']' * (fixed.count('[') - fixed.count(']'))
    # 补全对象
    if fixed.count('{') > fixed.count('}'):
        fixed += '}' * (fixed.count('{') - fixed.count('}'))
    # 补全字符串引号（如果以未闭合的引号结尾）
    if fixed.count('"') % 2 != 0:
        fixed += '"'
    # 移除末尾多余的逗号
    fixed = re.sub(r',\s*}', '}', fixed)
    fixed = re.sub(r',\s*]', ']', fixed)
    
    try:
        return json.loads(fixed)
    except json.JSONDecodeError:
        # 最后一搏：正则匹配 entities 和 relations
        try:
            ents = re.findall(r'"([^"]{2,})"', text[start:])
            entities = []
            for e in ents:
                if e not in ('subject', 'description', 'object', 'entities', 'relations', 'target_attrs'):
                    entities.append(e)
            entities = list(dict.fromkeys(entities))
            return {'entities': entities, 'relations': []}
        except:
            return None


def post_process(entities, relations, passage):
    """后处理：黑名单过滤 + 消歧去重 + 主客体一致性"""
    # 1. 黑名单过滤
    entities = [e for e in entities if e not in GENERIC_BLACKLIST]
    
    # 2. 消歧去重（保留顺序）
    seen = set()
    deduped_entities = []
    for e in entities:
        key = e.strip()
        if key and key not in seen:
            seen.add(key)
            deduped_entities.append(key)
    entities = deduped_entities
    
    # 3. 关系主客体一致性 + 自动补全 + 去重
    valid_set = set(entities)
    seen_rels = set()
    deduped_relations = []
    for r in relations:
        if not isinstance(r, dict):
            continue
        subj = r.get('subject', '')
        desc = r.get('description', '')
        obj = r.get('object', '')
        # description 不能太短或太长
        if len(desc) < 1 or len(desc) > 50:
            continue
        # 主客体若不在实体列表中，做模糊匹配（前缀/后缀匹配）
        for name, check in [('subject', subj), ('object', obj)]:
            if check not in valid_set:
                # 尝试在实体列表中找包含关系
                found = None
                for e in valid_set:
                    if check in e or e in check:
                        found = e
                        break
                if found:
                    if name == 'subject':
                        subj = found
                    else:
                        obj = found
                    valid_set.add(subj if name == 'subject' else obj)
                else:
                    # 仍未找到，将实体加入列表
                    entities.append(check)
                    valid_set.add(check)
        # 主客体相同则跳过
        if subj == obj:
            continue
        key = (subj, desc, obj)
        if key not in seen_rels:
            seen_rels.add(key)
            deduped_relations.append({'subject': subj, 'description': desc, 'object': obj})
    relations = deduped_relations
    
    return entities, relations


# ===== 加载测试集 =====
log(f"\n[2] 加载测试集: {TEST_PATH}")
test_data = []
with open(TEST_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line.strip())
        if 'passage' in d:
            test_data.append(d)
log(f"  共 {len(test_data)} 条 passage")

# ===== 批量处理 =====
log(f"\n[3] 开始推理 (batch_size={BATCH_SIZE}, max_new_tokens={MAX_NEW_TOKENS})")
results = []
t_start = time.time()

for batch_start in range(0, len(test_data), BATCH_SIZE):
    batch = test_data[batch_start:batch_start + BATCH_SIZE]
    batch_prompts = []
    sample_ids = []
    
    for s in batch:
        prompt = PROMPT_TPL.replace('{passage}', s['passage'])
        messages = [{"role": "user", "content": prompt}]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        batch_prompts.append(prompt_text)
        sample_ids.append(s['id'])
    
    # Tokenize
    inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(DEVICE)
    prompt_lens = inputs['attention_mask'].sum(dim=1).tolist()
    
    # 生成
    with torch.no_grad():
        try:
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        except torch.cuda.OutOfMemoryError:
            log(f"  [OOM] 第 {batch_start+1} 批 OOM")
            for sid in sample_ids:
                results.append({'id': sid, 'entities': [], 'relations': [], 'target_attrs': {}})
            torch.cuda.empty_cache()
            continue
    
    # 解码 + 解析
    for i, sid in enumerate(sample_ids):
        actual_len = prompt_lens[i]
        response = outputs[i][actual_len:]
        text = tokenizer.decode(response, skip_special_tokens=True).strip()
        
        entities = []
        relations = []
        parsed = extract_json(text)
        
        if parsed:
            raw_entities = parsed.get('entities', [])
            raw_relations = parsed.get('relations', [])
            if not isinstance(raw_entities, list): raw_entities = []
            if not isinstance(raw_relations, list): raw_relations = []
            
            # 后处理
            passage = batch[i]['passage']
            entities, relations = post_process(raw_entities, raw_relations, passage)
        else:
            log(f"  [WARN] {sid}: JSON解析失败，输出前200字: {text[:200]}")
        
        results.append({
            'id': sid,
            'entities': entities,
            'relations': relations,
            'target_attrs': {},
        })
        
        elapsed = time.time() - t_start
        log(f"  [{batch_start + i + 1}/{len(test_data)}] {sid}: entities={len(entities)}, relations={len(relations)}, {elapsed:.1f}s")
    
    del inputs, outputs
    torch.cuda.empty_cache()
    
    # 每10批保存检查点
    if (batch_start // BATCH_SIZE + 1) % 10 == 0:
        with open(CHECKPOINT, 'w', encoding='utf-8') as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        log(f"  [CHECKPOINT] 已保存 {len(results)} 条到 {CHECKPOINT}")

t_total = time.time() - t_start
log(f"\n[4] 完成! 总耗时: {t_total:.1f}s, 平均: {t_total/len(test_data):.1f}s/条")

total_ents = sum(len(r['entities']) for r in results)
total_rels = sum(len(r['relations']) for r in results)
total_empty_ents = sum(1 for r in results if not r['entities'])
total_empty_rels = sum(1 for r in results if not r['relations'])
log(f"  实体: 总{total_ents}, 平均{total_ents/len(results):.1f}/条, 空实体{total_empty_ents}")
log(f"  关系: 总{total_rels}, 平均{total_rels/len(results):.1f}/条, 空关系{total_empty_rels}")

# ===== 按测试集顺序输出 =====
log(f"\n[5] 保存结果: {OUTPUT_JSONL}")
with open(TEST_PATH, 'r', encoding='utf-8') as f:
    all_test = [json.loads(line.strip()) for line in f if line.strip()]

pred_map = {r['id']: r for r in results}
with open(OUTPUT_JSONL, 'w', encoding='utf-8') as f:
    for s in all_test:
        if s['id'] in pred_map:
            f.write(json.dumps(pred_map[s['id']], ensure_ascii=False) + '\n')
        else:
            f.write(json.dumps({'id': s['id'], 'entities': [], 'relations': [], 'target_attrs': {}}, ensure_ascii=False) + '\n')

log(f"  已保存 {len(all_test)} 条 (含图片占位)")
log("\nDone!")
log_file.close()

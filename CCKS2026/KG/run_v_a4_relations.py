"""A榜 v_a4: relations 抽取 prompt + few-shot 优化
动态加载 few-shot 5 条 (p_168/p_471/p_77/p_58/p_79)
对比 5 个变体 5-fold F1:
  A. baseline (v_a2 原版 3条人造)
  B. + 真实 gold 5 条 few-shot
  C. B + 强 prompt
  D. C + 长 text 2500 + 完整实体集
  E. LightGBM 预过滤候选对 + LLM 确认

用法:
  python run_v_a4_relations.py --mode cv       # 5-fold 交叉验证
  python run_v_a4_relations.py --mode predict  # 全量训练 + 测试集推理 + 提交文件

输出格式:
  submit.jsonl  — CCKS 标准格式: {"id":"p_xxx","entities":[...],"relations":[...]}
  submit.csv    — CSV表格: id,subject,description,object
"""
import os, sys, json, re, time, argparse
import csv, io
import jieba
import jieba.posseg as pseg
import numpy as np
from sklearn.model_selection import KFold
from vllm_utils import vllm_text
from lgb_filter import LGBFilter

_debug_logged = False  # 用于 eval_fold_lgb 第一条样本 debug 输出

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE = "/root/autodl-tmp/ccks"
DATA_DIR = f"{BASE}/dataset"
TRAIN = f"{DATA_DIR}/train.jsonl"
TEST  = f"{DATA_DIR}/test_b.jsonl"

N_FOLDS = 5
N_VAL = 5
LOG_FILE = f"{BASE}/output/run_log_v_a4.txt"

_log_f = open(LOG_FILE, 'w', encoding='utf-8')

def log(msg):
    print(msg, flush=True)
    _log_f.write(msg + '\n')
    _log_f.flush()

log("[start] v_a4: relations prompt + few-shot 优化")
log("time: " + time.strftime('%Y-%m-%d %H:%M:%S'))


def load_data():
    train = []
    with open(TRAIN, encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if d:
                train.append(d)
    p_data = [d for d in train if 'passage' in d]
    return train, p_data


def load_test():
    data = []
    with open(TEST, encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if d:
                data.append(d)
    p_data = [d for d in data if 'passage' in d]
    log(f"test: {len(data)} total, {len(p_data)} passage")
    return p_data


def build_entity_dict(p_data):
    d = set()
    for s in p_data:
        for e in s.get('entities', []):
            if len(e) >= 2:
                d.add(e)
    for e in d:
        jieba.add_word(e)
    return d


def load_few_shot(p_data, ids):
    by_id = {d['id']: d for d in p_data}
    examples = []
    for pid in ids:
        if pid in by_id:
            d = by_id[pid]
            examples.append({
                'id': pid,
                'text': d['passage'],
                'entities': d.get('entities', []),
                'relations': d.get('relations', [])
            })
    return examples


def render_fs(examples, compact=False, max_text=400):
    lines = []
    for i, ex in enumerate(examples, 1):
        text = ex['text']
        if compact:
            text = text[:200] + '...'
        elif len(text) > max_text:
            text = text[:max_text] + '...'
        rels_str = json.dumps(ex['relations'], ensure_ascii=False)
        lines.append("[ex" + str(i) + "]\ntext: " + text +
                     "\nents: " + '|'.join(ex['entities']) +
                     "\nrels: " + rels_str)
    return "\n\n".join(lines)


PROMPT_BASE = """You are a knowledge graph expert. Extract relations from the text, output strict JSON.

Requirements:
1. subject and object must be chosen from the given entity list
2. description describes the specific relation between subject and object
3. extract at least 15-25 relations covering all important associations
4. output format: {{"relations": [{{"subject": "<ent>", "description": "<rel>", "object": "<ent>"}}]}}

Examples:
{fs}

Now process:
Entity list: [{ents}]
Text: {text}

Output JSON directly."""


PROMPT_STRONG = """You are a knowledge graph expert. Task: extract ALL relations between entities from Chinese text.

## Task
1. Read the text carefully, understand each entity's meaning and the associations described
2. For the given entity list, scan all entity pairs that have evidence in the text
3. For each related pair, output one relation triple (subject, description, object)

## Key Requirements
- subject and object MUST appear in the entity list, EXACT spelling match
- description is a 5-25 char verb/preposition phrase directly expressing the text's association
- relations count: try >= 20, cover all important associations in the text
- each (subject, object) pair outputs at most 1 relation
- NEVER invent associations not in the text
- if a pair has no real association in the text, skip it

## 5 Examples (from real training data)

{fs}

## Now process

Entity list: [{ents}]

Text: {text}

Output all relations as JSON (no explanation):"""


PROMPT_FILTERED = """You are a knowledge graph expert. Given a text and candidate entity pairs, extract ALL relations described in the text and output them as triples.

## Task
For each candidate pair below (format: "subject → object"), check if the text describes a meaningful relation between them. If yes, output one triple. Skip pairs with no evidence.

## Output format - strict JSON, exactly:
{{"relations": [{{"subject": "...", "description": "...", "object": "..."}}]}}

## Description rules
- Length: 6-30 Chinese characters (from training data statistics: 90% of descriptions are in this range)
- Use a VERB-INCLUSIVE phrase that captures the specific relation in context
- Good examples from training data:
  * "位于" (short location relation)
  * "是商周时期的重要考古遗址" (attribute + context)
  * "于1935年12月9日爆发" (event + time)
  * "出土了大量青铜器" (action + object)
  * "标志着全民抗战的开始" (significance)
- BAD: single words like "帮助", "关系", part of" — these are too vague

## Example
Text: 成都平原位于四川省，是长江上游的重要平原。成都金沙遗址是商周时期的重要考古遗址，出土了大量青铜器。
Candidates: 成都平原 → 四川省 | 成都金沙遗址 → 商周时期 | 成都金沙遗址 → 青铜器 | 成都金沙遗址 → 成都平原
Output: {{"relations": [{{"subject": "成都平原", "description": "位于", "object": "四川省"}}, {{"subject": "成都金沙遗址", "description": "是商周时期的重要考古遗址", "object": "商周时期"}}, {{"subject": "成都金沙遗址", "description": "出土了大量", "object": "青铜器"}}, {{"subject": "成都金沙遗址", "description": "位于", "object": "成都平原"}}]}}

## Valid entity set (subject and object MUST be exactly one of these):
[{entity_list}]

## Extract ALL pairs with evidence — do not skip valid relations
Output {{"relations": []}} only if NONE of the candidates have any relation.

## Candidates:
{candidate_pairs}

## Text:
{text}

## JSON output:"""


def parse_relations(resp, entities):
    if not resp:
        return []
    # 去掉可能的 markdown 代码块标记
    resp = re.sub(r'^```(?:json)?\s*', '', resp.strip(), flags=re.MULTILINE)
    resp = re.sub(r'\s*```\s*$', '', resp, flags=re.MULTILINE)

    # 定位 JSON 对象范围
    m = re.search(r'\{[\s\S]*\}', resp)
    if not m:
        return []
    json_str = m.group()

    # 尝试解析 JSON（完整 + 截断容错）
    rels = _try_parse_json(json_str)
    if rels is None:
        return []

    ent_set = set(entities)
    seen = set()
    clean = []
    for rel in rels:
        s = str(rel.get('subject', '')).strip()
        o = str(rel.get('object', '')).strip()
        desc = str(rel.get('description', '')).strip()
        if not s or not o or not desc:
            continue
        if s not in ent_set or o not in ent_set:
            continue
        if s == o:
            continue
        key = (s, o)
        if key in seen:
            continue
        seen.add(key)
        clean.append({'subject': s, 'description': desc, 'object': o})
    return clean


def _try_parse_json(json_str):
    """尝试解析 JSON，支持截断容错"""
    # 1) 尝试完整解析
    try:
        d = json.loads(json_str)
        return d.get('relations', [])
    except json.JSONDecodeError:
        pass

    # 2) 截断容错: 补全各种可能的缺失括号
    for closer in [']}', ']}]}', ']}]}', ']}]}}}']:
        try:
            d = json.loads(json_str + closer)
            return d.get('relations', [])
        except json.JSONDecodeError:
            continue

    # 3) 截断容错: 去掉最后一个不完整的 entry 再补全
    # 找到最后一个完整的 JSON 对象
    try:
        # 去掉末尾的不完整内容（从最后一个 '{' 向前截断）
        last_complete = json_str.rfind('}')
        if last_complete > 0:
            partial = json_str[:last_complete + 1]
            for closer in [']}', ']}]}', ']}]}']:
                try:
                    d = json.loads(partial + closer)
                    return d.get('relations', [])
                except json.JSONDecodeError:
                    continue
    except Exception:
        pass

    return None


def jieba_full(text, dict_set, max_n=30):
    ents = set()
    for e in dict_set:
        if e in text and len(e) >= 2:
            ents.add(e)
    for w, flag in pseg.cut(text):
        if flag in ('nr', 'ns', 'nt', 'nz') and len(w) >= 2:
            ents.add(w)
    for m in re.finditer(r'《([^》]+)》', text):
        ents.add(m.group(1))
    for m in re.finditer(r'\d{4}年(?:\d{1,2}月)?(?:\d{1,2}日)?', text):
        ents.add(m.group(0))
    for m in re.finditer(r'\d{4}-\d{1,2}-\d{1,2}', text):
        ents.add(m.group(0))
    return list(ents)[:max_n]


def jieba_quick(text, dict_set, max_n=30):
    pred_ents = []
    for w, flag in pseg.cut(text):
        if flag in ('nr', 'ns', 'nt', 'nz') and len(w) >= 2:
            pred_ents.append(w)
    for m in re.finditer(r'《([^》]+)》', text):
        pred_ents.append(m.group(1))
    for m in re.finditer(r'\d{4}年(?:\d{1,2}月)?(?:\d{1,2}日)?', text):
        pred_ents.append(m.group(0))
    for e in dict_set:
        if e in text and len(e) >= 2:
            pred_ents.append(e)
    return list(dict.fromkeys(pred_ents))[:max_n]


def jieba_test(text, max_n=60):
    """对测试集通用实体提取，不依赖训练 entity_dict

    直接用 jieba 词性标注 + 正则提取测试文本中的实体：
      - nr: 人名  ns: 地名  nt: 机构  nz: 专有名词
      - 《》书名号内容
      - 日期格式
    适用于跨域测试集（test_b），实体可能在训练集中不存在。
    """
    pred_ents = []
    for w, flag in pseg.cut(text):
        if flag in ('nr', 'ns', 'nt', 'nz') and len(w) >= 2:
            pred_ents.append(w)
    for m in re.finditer(r'《([^》]+)》', text):
        pred_ents.append(m.group(1))
    for m in re.finditer(r'\d{4}年(?:\d{1,2}月)?(?:\d{1,2}日)?', text):
        pred_ents.append(m.group(0))
    for m in re.finditer(r'\d{4}-\d{1,2}-\d{1,2}', text):
        pred_ents.append(m.group(0))
    return list(dict.fromkeys(pred_ents))[:max_n]


def eval_fold(val_p, prompt_builder, text_limit=1500, use_full_ents=False, entity_dict=None):
    tp = fp = fn = 0
    for d in val_p:
        text = d['passage']
        gold_rels = d.get('relations', [])
        gold_set = set((r['subject'], r['object']) for r in gold_rels if r.get('subject') and r.get('object'))

        if use_full_ents and entity_dict is not None:
            pred_ents = jieba_full(text, entity_dict)
        else:
            pred_ents = jieba_quick(text, entity_dict) if entity_dict else []

        if not pred_ents or len(pred_ents) < 2:
            fn += len(gold_set)
            continue

        prompt = prompt_builder(text, pred_ents)
        resp = vllm_text(prompt)
        pred_rels = parse_relations(resp, pred_ents)
        pred_set = set((r['subject'], r['object']) for r in pred_rels)

        tp += len(pred_set & gold_set)
        fp += len(pred_set - gold_set)
        fn += len(gold_set - pred_set)

    p = tp / (tp + fp + 1e-9)
    r = tp / (tp + fn + 1e-9)
    f1 = 2 * p * r / (p + r + 1e-9) if (p + r) > 0 else 0.0
    return p, r, f1


def eval_fold_lgb(val_p, lgb_filter, prompt_builder, text_limit=1500, threshold=0.6,
                  entity_dict=None, max_pairs=20):
    """用 LightGBM 预过滤实体对后，再让 LLM 判断关系"""
    tp = fp = fn = 0
    for d in val_p:
        text = d['passage']
        gold_rels = d.get('relations', [])
        gold_set = set((r['subject'], r['object']) for r in gold_rels if r.get('subject') and r.get('object'))

        pred_ents = jieba_quick(text, entity_dict) if entity_dict else []
        if not pred_ents or len(pred_ents) < 2:
            fn += len(gold_set)
            continue

        filtered = lgb_filter.filter_pairs(pred_ents, text, threshold=threshold)
        # 限制候选对数量，避免 prompt 过长
        filtered = filtered[:max_pairs]
        if not filtered:
            fn += len(gold_set)
            continue

        # CRITICAL: 把候选对中的实体也加入 pred_ents，否则 LLM 输出的实体
        # 可能不在原文 jieba 结果中，被 parse_relations 过滤掉
        pair_ent_set = set()
        for e1, e2, prob in filtered:
            pair_ent_set.add(e1)
            pair_ent_set.add(e2)
        pred_ents = list(set(pred_ents) | pair_ent_set)

        pair_lines = []
        for i, (e1, e2, prob) in enumerate(filtered, 1):
            pair_lines.append(f'{i}. {e1} → {e2}')
        pairs_str = "\n".join(pair_lines)

        # 构建实体列表字符串，限制 50 个防止 prompt 过长
        ents_str = ", ".join(pred_ents[:50])
        prompt = prompt_builder(text[:text_limit], pairs_str, ents_str)
        resp = vllm_text(prompt, max_tokens=3000)
        # 使用 pred_ents 做实体过滤（与 prompt 中的 entity_list 一致）
        pred_rels = parse_relations(resp, pred_ents)

        # DEBUG: 打印第一条样本的详细信息
        global _debug_logged
        if not _debug_logged:
            log("\n=== 🔍 E_lgb_filter 第一条样本 DEBUG ===")
            log(f"    gold_rels: {len(gold_rels)}")
            log(f"    pred_ents (before merge): {len(jieba_quick(text, entity_dict) if entity_dict else [])}")
            log(f"    filtered pairs: {len(filtered)}")
            log(f"    resp len: {len(resp)} chars")
            log(f"    RAW RESPONSE:\n{repr(resp)}")
            log(f"    parsed: {len(pred_rels)} relations")
            log("=== 🔍 DEBUG END ===")
            _debug_logged = True

        pred_set = set((r['subject'], r['object']) for r in pred_rels)

        tp += len(pred_set & gold_set)
        fp += len(pred_set - gold_set)
        fn += len(gold_set - pred_set)

    p = tp / (tp + fp + 1e-9)
    r = tp / (tp + fn + 1e-9)
    f1 = 2 * p * r / (p + r + 1e-9) if (p + r) > 0 else 0.0
    return p, r, f1


# ========== 提交文件输出 ==========

def save_submission_jsonl(predictions, output_path):
    """保存为 CCKS 标准 JSONL 格式
    每行: {"id":"p_xxx","entities":["A","B",...],"relations":[{"subject":"A","description":"...","object":"B"},...]}
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in predictions:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    log(f"  [提交] JSONL 保存至 {output_path}  ({len(predictions)} 条)")


def save_submission_csv(predictions, output_path):
    """保存为 CSV 表格格式 (展开 relations 为多行)
    列: id, subject, description, object
    """
    with open(output_path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'subject', 'description', 'object'])
        total_rows = 0
        for item in predictions:
            doc_id = item['id']
            for rel in item.get('relations', []):
                writer.writerow([doc_id, rel['subject'], rel['description'], rel['object']])
                total_rows += 1
    log(f"  [提交] CSV 保存至 {output_path}  ({total_rows} 行)")


def predict_on_test(test_p, lgb_filter, prompt_builder, entity_dict, threshold=0.6, text_limit=1500, max_pairs=20):
    """在测试集上逐条推理，返回提交格式的 predictions"""
    predictions = []
    t_start = time.time()

    for idx, d in enumerate(test_p):
        text = d['passage']
        doc_id = d['id']
        t0 = time.time()

        pred_ents = jieba_test(text, max_n=60)

        if pred_ents and len(pred_ents) >= 2:
            filtered = lgb_filter.filter_pairs(pred_ents, text, threshold=threshold)
            filtered = filtered[:max_pairs]
            if filtered:
                # 把候选对中的实体也加入 pred_ents
                pair_ent_set = set()
                for e1, e2, prob in filtered:
                    pair_ent_set.add(e1)
                    pair_ent_set.add(e2)
                pred_ents = list(set(pred_ents) | pair_ent_set)

                pair_lines = []
                for i, (e1, e2, prob) in enumerate(filtered, 1):
                    pair_lines.append(f'{i}. {e1} → {e2}')
                pairs_str = "\n".join(pair_lines)
                ents_str = ", ".join(pred_ents[:50])
                prompt = prompt_builder(text[:text_limit], pairs_str, ents_str)
                resp = vllm_text(prompt, max_tokens=3000)
                pred_rels = parse_relations(resp, pred_ents)
            else:
                pred_rels = []
        else:
            pred_rels = []

        predictions.append({
            'id': doc_id,
            'entities': pred_ents,
            'relations': pred_rels,
            'target_attrs': {}
        })

        elapsed = time.time() - t0
        log(f"  [{idx+1}/{len(test_p)}] {doc_id}: {len(pred_rels)} rels, {elapsed:.0f}s")

    total_time = time.time() - t_start
    avg_time = total_time / len(test_p)
    log(f"\n  [耗时] 测试集 {len(test_p)} 条共计 {total_time:.0f}s (平均 {avg_time:.0f}s/条)")
    log(f"  [耗时] 约 {total_time/60:.1f} 分钟")
    return predictions


def infer_single_lgb(d, lgb_filter, prompt_builder, entity_dict, threshold=0.6, text_limit=1500, max_pairs=20):
    """对单条数据做推理（含 LightGBM 过滤）"""
    text = d['passage']
    pred_ents = jieba_quick(text, entity_dict) if entity_dict else []
    if not pred_ents or len(pred_ents) < 2:
        return [], pred_ents

    filtered = lgb_filter.filter_pairs(pred_ents, text, threshold=threshold)
    filtered = filtered[:max_pairs]
    if not filtered:
        return [], pred_ents

    # 把候选对中的实体也加入 pred_ents
    pair_ent_set = set()
    for e1, e2, prob in filtered:
        pair_ent_set.add(e1)
        pair_ent_set.add(e2)
    pred_ents = list(set(pred_ents) | pair_ent_set)

    pair_lines = []
    for i, (e1, e2, prob) in enumerate(filtered, 1):
        pair_lines.append(f'{i}. {e1} → {e2}')
    pairs_str = "\n".join(pair_lines)

    prompt = prompt_builder(text[:text_limit], pairs_str)
    resp = vllm_text(prompt, max_tokens=3000)
    pred_rels = parse_relations(resp, entity_dict if entity_dict else pred_ents)
    return pred_rels, pred_ents


# ========== 主流程 ==========

def run_cv(threshold=0.6):
    """5-fold 交叉验证"""
    log("\n" + "=" * 50)
    log("模式: cv — 5-fold 交叉验证")
    log(f"LightGBM 阈值: {threshold}")
    log(f"预计耗时: 5个变体 × 5 fold × 5 sample × 25s ≈ 1.5-2 小时 (A10)")
    log("=" * 50)

    train, p_data = load_data()
    log(f"train={len(train)}, p_data={len(p_data)}")

    entity_dict = build_entity_dict(p_data)
    log(f"entity_dict size: {len(entity_dict)}")

    # few-shot
    fs_real_list = load_few_shot(p_data, ['p_168', 'p_471', 'p_77', 'p_58', 'p_79'])
    log(f"real few-shot: {[ex['id'] for ex in fs_real_list]}")
    fs_real = render_fs(fs_real_list, compact=False, max_text=400)

    fs_orig_list = [
        {"text": "Jinsha site is the most significant archaeological discovery in Sichuan after Sanxingdui.",
         "entities": ["Jinsha", "Sichuan", "Sanxingdui"],
         "relations": [{"subject": "Jinsha", "description": "is located in", "object": "Sichuan"}]},
        {"text": "Lu Buwei helped the Qin prince Yiren who was a hostage in Zhao state.",
         "entities": ["Lu Buwei", "Yiren", "Zhao", "Qin"],
         "relations": [{"subject": "Yiren", "description": "was hostage in", "object": "Zhao"}]},
        {"text": "Hui-style architecture features white walls and horse-head walls.",
         "entities": ["Hui-style", "white-walls", "horse-head-walls"],
         "relations": [{"subject": "Hui-style", "description": "features", "object": "white-walls"}]}
    ]
    fs_orig = render_fs(fs_orig_list, compact=True)

    def pb_A(text, ents):
        ents_q = ", ".join(['"' + e + '"' for e in ents])
        return PROMPT_BASE.format(fs=fs_orig, ents=ents_q, text=text[:1500])

    def pb_B(text, ents):
        ents_q = ", ".join(['"' + e + '"' for e in ents])
        return PROMPT_BASE.format(fs=fs_real, ents=ents_q, text=text[:1500])

    def pb_C(text, ents):
        ents_q = ", ".join(['"' + e + '"' for e in ents])
        return PROMPT_STRONG.format(fs=fs_real, ents=ents_q, text=text[:1500])

    def pb_D(text, ents):
        ents_q = ", ".join(['"' + e + '"' for e in ents])
        return PROMPT_STRONG.format(fs=fs_real, ents=ents_q, text=text[:2500])

    variants = [
        ("A_baseline", pb_A, 1500, False),
        ("B_real_fewshot", pb_B, 1500, False),
        ("C_strong_prompt", pb_C, 1500, False),
        ("D_strong_long_full_ents", pb_D, 2500, True),
    ]

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    results = {}

    for name, builder, tlim, use_full in variants:
        log(f"\n--- variant {name} ---")
        f1s = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(p_data)):
            val_p = [p_data[i] for i in val_idx[:N_VAL]]
            t0 = time.time()
            p, r, f1 = eval_fold(val_p, builder, text_limit=tlim,
                                 use_full_ents=use_full, entity_dict=entity_dict)
            f1s.append(f1)
            log(f"  Fold{fold+1}: P={p:.3f} R={r:.3f} F1={f1:.3f} ({time.time()-t0:.0f}s)")
        avg = sum(f1s) / len(f1s)
        results[name] = (f1s, avg)
        log(f"  >> {name} 5-fold avg F1={avg:.3f}, folds={['%.3f'%f for f in f1s]}")

    # === Variant E ===
    log("\n--- variant E_lgb_filter ---")
    lgb_model_path = f"{BASE}/lgb_filter.pkl"
    if not os.path.exists(lgb_model_path):
        log(f"  SKIP: {lgb_model_path} not found")
    else:
        lgb_flt = LGBFilter(lgb_model_path)
        lgb_threshold = threshold

        def pb_E(text, pairs_str, ents_str):
            return PROMPT_FILTERED.format(
                candidate_pairs=pairs_str, text=text,
                entity_list=ents_str)

        f1s_e = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(p_data)):
            val_p = [p_data[i] for i in val_idx[:N_VAL]]
            t0 = time.time()
            p, r, f1 = eval_fold_lgb(val_p, lgb_flt, pb_E, text_limit=1500,
                                     threshold=lgb_threshold, entity_dict=entity_dict)
            f1s_e.append(f1)
            log(f"  Fold{fold+1}: P={p:.3f} R={r:.3f} F1={f1:.3f} ({time.time()-t0:.0f}s)")
        avg_e = sum(f1s_e) / len(f1s_e)
        results["E_lgb_filter"] = (f1s_e, avg_e)
        log(f"  >> E_lgb_filter 5-fold avg F1={avg_e:.3f}, folds={['%.3f'%f for f in f1s_e]}")

    log("\n=== 5-fold F1 comparison ===")
    for name, (f1s, avg) in results.items():
        log(f"  {name.ljust(30)}: avg={avg:.3f}  folds={['%.3f'%f for f in f1s]}")


def run_predict(threshold=0.6):
    """全量数据训练 + 测试集推理 + 生成提交文件"""
    log("\n" + "=" * 50)
    log("模式: predict — 测试集推理 + 提交文件生成")
    log(f"LightGBM 阈值: {threshold}")
    log("预计耗时: 200 条 × 25s ≈ 83 分钟 (A10)")
    log("=" * 50)

    train, p_data = load_data()
    entity_dict = build_entity_dict(p_data)
    log(f"entity_dict size: {len(entity_dict)}")

    # 加载 LightGBM
    lgb_model_path = f"{BASE}/lgb_filter.pkl"
    if not os.path.exists(lgb_model_path):
        log(f"ERROR: {lgb_model_path} not found!")
        return
    lgb_flt = LGBFilter(lgb_model_path)
    lgb_threshold = threshold

    def pb_E(text, pairs_str, ents_str):
        return PROMPT_FILTERED.format(
            candidate_pairs=pairs_str, text=text,
            entity_list=ents_str)

    # 读全部测试集（含 passage 和图片条目）
    all_test = []
    with open(TEST, encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if d:
                all_test.append(d)
    test_p = [d for d in all_test if 'passage' in d]
    log(f"测试集: {len(all_test)} 总, {len(test_p)} 条 passage")

    # 推理 passage 条目
    predictions_map = {}  # id -> prediction
    passage_preds = predict_on_test(test_p, lgb_flt, pb_E, entity_dict,
                                    threshold=lgb_threshold, text_limit=1500)
    for p in passage_preds:
        predictions_map[p['id']] = p

    # 合并全部条目（保持原始顺序）
    all_predictions = []
    for d in all_test:
        doc_id = d['id']
        if doc_id in predictions_map:
            all_predictions.append(predictions_map[doc_id])
        else:
            # 图片条目：空 entities + 空 relations
            all_predictions.append({
                'id': doc_id,
                'entities': [],
                'relations': []
            })

    # 保存 JSONL
    jsonl_path = f"{BASE}/output/submit_e_lgb.jsonl"
    save_submission_jsonl(all_predictions, jsonl_path)

    # 保存 CSV
    csv_path = f"{BASE}/output/submit_e_lgb.csv"
    save_submission_csv(all_predictions, csv_path)

    # 统计
    total_rels = sum(len(p['relations']) for p in all_predictions)
    total_passage_rels = sum(len(p['relations']) for p in passage_preds)
    avg_rels = total_passage_rels / len(passage_preds) if passage_preds else 0
    log(f"\n  [统计] 总计 {len(all_predictions)} 条提交 ({len(all_test)} 测试集)")
    log(f"  [统计] 文本条目 {len(passage_preds)} 条, 共 {total_passage_rels} 个关系, 平均 {avg_rels:.1f} 个/条")
    log(f"  [统计] 图片条目 {len(all_predictions) - len(passage_preds)} 条 (空关系)")
    log(f"  [完成] JSONL: {jsonl_path}")
    log(f"  [完成] CSV:   {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="CCKS 关系抽取 — LightGBM + LLM 方案")
    parser.add_argument('--mode', choices=['cv', 'predict'], default='cv',
                        help="cv: 5-fold交叉验证 | predict: 测试集推理+生成提交文件")
    parser.add_argument('--threshold', type=float, default=0.6,
                        help="LightGBM 过滤阈值 (默认 0.6)")
    args = parser.parse_args()

    if args.mode == 'cv':
        run_cv(threshold=args.threshold)
    elif args.mode == 'predict':
        run_predict(threshold=args.threshold)


if __name__ == '__main__':
    main()

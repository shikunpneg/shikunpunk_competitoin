"""A榜 v_a1_infer.py - 用全量数据训练 + 推理 test_a
- 任务一: jieba词典 + BERT ensemble  (entities)
- 任务一: LLM (Ollama qwen2.5:7b) 抽 relations
- 任务二: 训练集 100条 target_attrs 众数模板
- 输出: dataset/submit_v_a1.csv
"""
import os, sys, json, time, re, csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from torchcrf import CRF
from collections import Counter
import jieba
import jieba.posseg as pseg
import requests

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE = r"E:\ccks\KG"
DATA_DIR = f"{BASE}/dataset"
TRAIN = f"{DATA_DIR}/train.jsonl"
TEST = f"{DATA_DIR}/test_a.jsonl"
MODEL_DIR = f"{BASE}/models/bert_crf_ner"
os.makedirs(MODEL_DIR, exist_ok=True)
CACHE = f"{BASE}/cache_a_v_a1"
os.makedirs(CACHE, exist_ok=True)

BERT_NAME = "bert-base-chinese"
MAX_LEN = 256
BATCH_SIZE = 8
EPOCHS = 3
LR_BERT = 3e-5
LR_HEAD = 1e-3
SEED = 42

LABEL2ID = {"O": 0, "B-ENTITY": 1, "I-ENTITY": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
NUM_LABELS = len(LABEL2ID)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_span(text, entity):
    spans = []; start = 0
    while True:
        idx = text.find(entity, start)
        if idx == -1: break
        spans.append((idx, idx + len(entity))); start = idx + 1
    return spans


def bio_label(text, entities):
    chars = list(text); labels = ["O"] * len(chars)
    sorted_ents = sorted(entities, key=len, reverse=True)
    used = [False] * len(chars)
    for ent in sorted_ents:
        if not ent or len(ent) < 2: continue
        for start, end in find_span(text, ent):
            if any(used[i] for i in range(start, end)): continue
            if end > len(chars): continue
            labels[start] = "B-ENTITY"
            for i in range(start+1, end):
                labels[i] = "I-ENTITY"; used[i] = True
            used[start] = True
    return chars, labels


# ===== jieba 词典 =====
def build_entity_dict(train_data):
    ent_counter = Counter()
    for d in train_data:
        for e in d.get('entities', []):
            if len(e) >= 2:
                ent_counter[e] += 1
    entity_dict = set(ent_counter.keys())
    for e in entity_dict:
        jieba.add_word(e)
    log(f"  词典大小: {len(entity_dict)}")
    return entity_dict


def jieba_extract(text, entity_dict, max_n=40):
    ents = set()
    for e in entity_dict:
        if e in text:
            ents.add(e)
    for w, flag in pseg.cut(text):
        if flag in ('nr', 'ns', 'nt', 'nz') and len(w) >= 2:
            ents.add(w)
    for m in re.finditer(r'《([^》]+)》', text):
        ents.add(m.group(1))
    for m in re.finditer(r'"([^"]+)"', text):
        if 2 <= len(m.group(1)) <= 20:
            ents.add(m.group(1))
    for m in re.finditer(r'\d{4}年(?:\d{1,2}月)?(?:\d{1,2}日)?', text):
        ents.add(m.group(0))
    for m in re.finditer(r'\d{4}-\d{1,2}-\d{1,2}', text):
        ents.add(m.group(0))
    return list(ents)[:max_n]


# ===== BERT+CRF =====
class NERDataset(Dataset):
    def __init__(self, samples, tokenizer, max_len=MAX_LEN):
        self.samples = samples; self.tokenizer = tokenizer; self.max_len = max_len
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        s = self.samples[idx]
        chars = s['chars'][:self.max_len-2]; labels = s['labels'][:self.max_len-2]
        encode = self.tokenizer(chars, is_split_into_words=True, return_tensors='pt',
                                padding='max_length', truncation=True, max_length=self.max_len)
        word_ids = encode.word_ids(0); aligned = []; prev = None
        for wid in word_ids:
            if wid is None: aligned.append(-100)
            elif wid != prev: aligned.append(LABEL2ID[labels[wid]])
            else: aligned.append(-100)
            prev = wid
        return {'input_ids': encode['input_ids'].squeeze(0),
                'attention_mask': encode['attention_mask'].squeeze(0),
                'token_type_ids': encode.get('token_type_ids', torch.zeros_like(encode['input_ids'])).squeeze(0),
                'labels': torch.tensor(aligned, dtype=torch.long), 'chars': chars}


def custom_collate(batch):
    return {'input_ids': torch.stack([b['input_ids'] for b in batch]),
            'attention_mask': torch.stack([b['attention_mask'] for b in batch]),
            'token_type_ids': torch.stack([b['token_type_ids'] for b in batch]),
            'labels': torch.stack([b['labels'] for b in batch]),
            'chars': [b['chars'] for b in batch]}


class BertCRFModel(nn.Module):
    def __init__(self, bert_name, num_labels):
        super().__init__()
        self.bert = AutoModel.from_pretrained(bert_name)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
        self.crf = CRF(num_labels, batch_first=True)
    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None):
        kw = {'input_ids': input_ids, 'attention_mask': attention_mask}
        if token_type_ids is not None: kw['token_type_ids'] = token_type_ids
        out = self.bert(**kw); seq = self.dropout(out[0])
        emissions = self.classifier(seq); mask = attention_mask.bool()
        if labels is not None:
            crf_labels = labels.clone(); crf_labels[labels == -100] = 0
            return -self.crf(emissions, crf_labels, mask=mask)
        else:
            return self.crf.decode(emissions, mask=mask)


def predict_bert(model, tokenizer, text):
    chars = list(text)[:MAX_LEN-2]
    encode = tokenizer(chars, is_split_into_words=True, return_tensors='pt',
                       padding='max_length', truncation=True, max_length=MAX_LEN)
    input_ids = encode['input_ids'].to(device)
    attention_mask = encode['attention_mask'].to(device)
    token_type_ids = encode.get('token_type_ids', torch.zeros_like(input_ids)).to(device)
    with torch.no_grad():
        preds = model(input_ids, attention_mask, token_type_ids)
    pred_seq = preds[0][:len(chars)]
    entities = []; cur = ""
    for j, tag_id in enumerate(pred_seq):
        tag = ID2LABEL[tag_id]
        if tag == "B-ENTITY":
            if cur: entities.append(cur)
            cur = chars[j] if j < len(chars) else ""
        elif tag == "I-ENTITY":
            cur += chars[j] if j < len(chars) else ""
        else:
            if cur: entities.append(cur); cur = ""
    if cur: entities.append(cur)
    return [e for e in entities if len(e) >= 2]


# ===== LLM 抽 relations (Ollama) =====
def llm_extract_relations(text, entities):
    """用 Ollama qwen2.5:7b 抽 relations, 强 prompt"""
    if not entities:
        return []
    ents_str = "、".join(entities[:30])
    prompt = f"""你是知识图谱构建专家。从下列中文文本中，提取实体之间的所有关系。

要求：
1. 关系用三元组 (subject, description, object) 表示
2. subject 和 object 必须从给定实体列表中选
3. 至少抽取 15-25 个关系，覆盖文本中所有重要关联
4. description 要具体（如"位于"/"出土"/"由...建造"等），不要空泛词
5. 严格 JSON 格式: {{"relations": [{{"subject": "...", "description": "...", "object": "..."}}]}}

实体列表: {ents_str}

文本: {text}

输出 JSON:"""
    try:
        r = requests.post("http://localhost:11434/api/generate",
                          json={"model": "qwen2.5:3b", "prompt": prompt, "stream": False},
                          timeout=60)
        resp = r.json().get('response', '')
        # 解析 JSON
        import re as re2
        m = re2.search(r'\{.*\}', resp, re2.DOTALL)
        if m:
            d = json.loads(m.group())
            rels = d.get('relations', [])
            # 过滤: subject/object 必须在 entities 里
            ent_set = set(entities)
            rels = [rel for rel in rels
                    if rel.get('subject') in ent_set and rel.get('object') in ent_set
                    and rel.get('description')]
            return rels
    except Exception as e:
        log(f"  LLM 错误: {e}")
    return []


# ===== 任务二: 训练集众数 =====
def get_t2_default(train_data):
    """任务二: 用训练集第一个样本的 target_attrs 当模板"""
    t_train = [d for d in train_data if 'target_attrs' in d]
    type_default = {}
    for d in t_train:
        et = d.get('type', 'unknown')
        if et not in type_default:
            type_default[et] = d['target_attrs']
    return type_default


# ===== 主流程 =====
def main():
    log("=== A榜 v_a1_infer: 全量训练+推理 ===")
    train_data = []
    with open(TRAIN, encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if d: train_data.append(d)
    test_data = []
    with open(TEST, encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if d: test_data.append(d)
    log(f"  训练: {len(train_data)}, 测试: {len(test_data)}")

    # 1. jieba 词典
    log("\n[1] jieba 词典")
    entity_dict = build_entity_dict([d for d in train_data if 'passage' in d])

    # 2. BERT 全量训练
    log("\n[2] BERT 全量训练")
    p_train = [d for d in train_data if 'passage' in d and 'entities' in d]
    train_samples = []
    for d in p_train:
        chars, labels = bio_label(d['passage'], d.get('entities', []))
        if chars:
            train_samples.append({'chars': chars, 'labels': labels, 'entities': d.get('entities', [])})
    log(f"  训练样本: {len(train_samples)}")

    tokenizer = AutoTokenizer.from_pretrained(BERT_NAME)
    train_ds = NERDataset(train_samples, tokenizer)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=custom_collate)
    model = BertCRFModel(BERT_NAME, NUM_LABELS).to(device)
    bert_params = list(model.bert.parameters())
    head_params = list(model.classifier.parameters()) + list(model.crf.parameters())
    optimizer = torch.optim.AdamW([
        {'params': bert_params, 'lr': LR_BERT},
        {'params': head_params, 'lr': LR_HEAD}
    ])
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps*0.1), num_training_steps=total_steps
    )

    for epoch in range(EPOCHS):
        model.train()
        t0 = time.time()
        for batch in train_loader:
            loss = model(batch['input_ids'].to(device), batch['attention_mask'].to(device),
                        batch['token_type_ids'].to(device), batch['labels'].to(device))
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step()
        log(f"  Epoch {epoch+1}/{EPOCHS} | {time.time()-t0:.1f}s")
    torch.save(model.state_dict(), f"{MODEL_DIR}/v_a1_bert_crf.pt")
    log(f"  保存模型: v_a1_bert_crf.pt")

    # 3. 任务一: Ensemble + LLM relations
    log("\n[3] 任务一推理 (BERT + jieba + LLM relations)")
    p_test = [d for d in test_data if 'passage' in d]
    t_test = [d for d in test_data if 'media_paths' in d]

    p_results = {}
    for i, s in enumerate(p_test):
        pid = s['id']
        text = s['passage']
        b_ents = set(predict_bert(model, tokenizer, text))
        j_ents = set(jieba_extract(text, entity_dict))
        # Ensemble: 并集
        all_ents = list(b_ents | j_ents)
        # LLM 抽 relations
        rels = llm_extract_relations(text, all_ents)
        p_results[pid] = {'entities': all_ents, 'relations': rels, 'target_attrs': {}}
        # 写 cache
        with open(f"{CACHE}/{pid}.json", 'w', encoding='utf-8') as f:
            json.dump(p_results[pid], f, ensure_ascii=False)
        if (i+1) % 20 == 0 or i < 5:
            log(f"  [{i+1}/{len(p_test)}] {pid}: {len(all_ents)} ents, {len(rels)} rels")

    log(f"  任务一完成: {len(p_results)} 条")

    # 4. 任务二: 训练集众数
    log("\n[4] 任务二 (训练集众数)")
    type_default = get_t2_default(train_data)
    log(f"  type 默认值: {list(type_default.keys())}")

    t_results = {}
    for s in t_test:
        pid = s['id']
        et = s.get('type', 'unknown')
        attrs = type_default.get(et, {})
        if not attrs and type_default:
            attrs = list(type_default.values())[0]
        # deep copy
        attrs = json.loads(json.dumps(attrs)) if attrs else {}
        t_results[pid] = {'entities': [], 'relations': [], 'target_attrs': attrs}
        with open(f"{CACHE}/{pid}.json", 'w', encoding='utf-8') as f:
            json.dump(t_results[pid], f, ensure_ascii=False)
    log(f"  任务二完成: {len(t_results)} 条")

    # 5. 合并+写文件
    log("\n[5] 合并+写文件")
    all_results = []
    for s in test_data:
        pid = s['id']
        r = p_results.get(pid) or t_results.get(pid) or {'entities': [], 'relations': [], 'target_attrs': {}}
        all_results.append({'id': pid, **r})

    p_n = sum(1 for r in all_results if r['id'].startswith('p_'))
    t_n = sum(1 for r in all_results if r['id'].startswith('t'))
    p_ents = sum(len(r['entities']) for r in all_results if r['id'].startswith('p_'))
    p_rels = sum(len(r['relations']) for r in all_results if r['id'].startswith('p_'))
    t_vf = sum(len(r['target_attrs'].get('visual_features', [])) for r in all_results if r['id'].startswith('t'))
    log(f"  任务一: {p_n}条, 总实体{p_ents} (avg {p_ents/max(1,p_n):.1f}), 关系{p_rels} (avg {p_rels/max(1,p_n):.1f})")
    log(f"  任务二: {t_n}条, 总vf {t_vf} (avg {t_vf/max(1,t_n):.1f})")

    OUT_CSV = f"{DATA_DIR}/submit_v_a1.csv"
    OUT_JSONL = f"{DATA_DIR}/submit_v_a1.jsonl"
    with open(OUT_JSONL, 'w', encoding='utf-8') as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(OUT_CSV, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(['id', 'entities', 'relations', 'target_attrs'])
        for r in all_results:
            w.writerow([r['id'],
                       json.dumps(r['entities'], ensure_ascii=False),
                       json.dumps(r['relations'], ensure_ascii=False),
                       json.dumps(r['target_attrs'], ensure_ascii=False)])

    log(f"  输出: {OUT_CSV}")
    log(f"  输出: {OUT_JSONL}")


if __name__ == '__main__':
    main()

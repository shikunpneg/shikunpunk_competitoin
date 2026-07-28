"""A榜正确评估 - 5-fold 训练+评估 (与之前 eval_v_a1.py 一致)
目标: 验证 submit_v_a1.csv 实际能拿多少 F1
策略: 用 train 80% 训练, 20% 验证 (5-fold 平均)
"""
import os, sys, json, time, re
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from torchcrf import CRF
from sklearn.model_selection import KFold
from collections import Counter
import jieba
import jieba.posseg as pseg
import requests

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE = r"E:\ccks\KG"
DATA_DIR = f"{BASE}/dataset"
TRAIN = f"{DATA_DIR}/train.jsonl"

BERT_NAME = "bert-base-chinese"
MAX_LEN = 256
BATCH_SIZE = 8
EPOCHS = 3
LR_BERT = 3e-5
LR_HEAD = 1e-3
SEED = 42
N_FOLDS = 5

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


def build_entity_dict(train_data_subset):
    ent_counter = Counter()
    for d in train_data_subset:
        for e in d.get('entities', []):
            if len(e) >= 2:
                ent_counter[e] += 1
    return set(ent_counter.keys())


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


def llm_extract_relations(text, entities):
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
        m = re.search(r'\{.*\}', resp, re.DOTALL)
        if m:
            d = json.loads(m.group())
            rels = d.get('relations', [])
            ent_set = set(entities)
            rels = [rel for rel in rels
                    if rel.get('subject') in ent_set and rel.get('object') in ent_set
                    and rel.get('description')]
            return rels
    except Exception as e:
        pass
    return []


def main():
    log("=== A榜 正确 5-fold 评估 (entities + relations + task2) ===")
    train_data = []
    with open(TRAIN, encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if d: train_data.append(d)
    log(f"  训练: {len(train_data)}")

    p_data = [d for d in train_data if 'passage' in d]
    t_data = [d for d in train_data if 'target_attrs' in d]
    log(f"  任务一: {len(p_data)}, 任务二: {len(t_data)}")

    tokenizer = AutoTokenizer.from_pretrained(BERT_NAME)
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    # ===== 任务一 5-fold =====
    log("\n=== 任务一 5-fold 评估 ===")
    e_f1s, r_f1s = [], []

    for fold, (train_idx, val_idx) in enumerate(kf.split(p_data)):
        log(f"\n--- Fold {fold+1}/{N_FOLDS} ---")
        # 训练集
        train_p = [p_data[i] for i in train_idx]
        val_p = [p_data[i] for i in val_idx]

        # 词典 (仅用 train 部分)
        entity_dict = build_entity_dict(train_p)
        for e in entity_dict: jieba.add_word(e)

        # BERT 训练
        train_samples = []
        for d in train_p:
            chars, labels = bio_label(d['passage'], d.get('entities', []))
            if chars:
                train_samples.append({'chars': chars, 'labels': labels, 'entities': d.get('entities', [])})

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
            for batch in train_loader:
                loss = model(batch['input_ids'].to(device), batch['attention_mask'].to(device),
                            batch['token_type_ids'].to(device), batch['labels'].to(device))
                optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step(); scheduler.step()
        log(f"  Fold{fold+1} 训练完成")

        # 评估 val
        model.eval()
        e_tp, e_fp, e_fn = 0, 0, 0
        r_tp, r_fp, r_fn = 0, 0, 0
        with torch.no_grad():
            for d in val_p:
                text = d['passage']
                gold_e = set(d.get('entities', []))
                gold_r = set()
                for r in d.get('relations', []):
                    if r.get('subject') and r.get('object'):
                        gold_r.add((r['subject'], r['object']))

                # Predict entities (BERT + jieba)
                b_ents = set(predict_bert(model, tokenizer, text))
                j_ents = set(jieba_extract(text, entity_dict))
                pred_e = b_ents | j_ents

                e_tp += len(pred_e & gold_e)
                e_fp += len(pred_e - gold_e)
                e_fn += len(gold_e - pred_e)

                # Predict relations (LLM)
                pred_rels = llm_extract_relations(text, list(pred_e))
                pred_r = set((r['subject'], r['object']) for r in pred_rels)
                r_tp += len(pred_r & gold_r)
                r_fp += len(pred_r - gold_r)
                r_fn += len(gold_r - pred_r)

        e_p = e_tp/(e_tp+e_fp+1e-9); e_r = e_tp/(e_tp+e_fn+1e-9)
        e_f1 = 2*e_p*e_r/(e_p+e_r+1e-9)
        r_p = r_tp/(r_tp+r_fp+1e-9); r_r = r_tp/(r_tp+r_fn+1e-9)
        r_f1 = 2*r_p*r_r/(r_p+r_r+1e-9)
        e_f1s.append(e_f1); r_f1s.append(r_f1)
        log(f"  Fold{fold+1}: entity F1={e_f1:.3f} (P={e_p:.3f} R={e_r:.3f}) | relation F1={r_f1:.3f} (P={r_p:.3f} R={r_r:.3f})")
        del model
        torch.cuda.empty_cache()

    avg_e_f1 = sum(e_f1s) / N_FOLDS
    avg_r_f1 = sum(r_f1s) / N_FOLDS
    log(f"\n=== 任务一 5-fold 平均 ===")
    log(f"  Entity F1: {avg_e_f1:.3f}")
    log(f"  Relation F1: {avg_r_f1:.3f}")

    # ===== 任务二 5-fold (训练集众数策略) =====
    log("\n=== 任务二 5-fold 评估 ===")
    t2_f1s = []
    for fold, (train_idx, val_idx) in enumerate(kf.split(t_data)):
        train_t = [t_data[i] for i in train_idx]
        val_t = [t_data[i] for i in val_idx]

        # 训练集众数: 按 type 分组, 取第一个样本的 target_attrs
        type_default = {}
        for d in train_t:
            et = d.get('type', 'unknown')
            if et not in type_default:
                type_default[et] = d.get('target_attrs', {})

        # 评估 val
        tp, fp, fn = 0, 0, 0
        for d in val_t:
            et = d.get('type', 'unknown')
            pred = type_default.get(et, list(type_default.values())[0] if type_default else {})
            # 转扁平 set
            def flat(d):
                s = set()
                if not isinstance(d, dict): return s
                for k, v in d.items():
                    if isinstance(v, dict):
                        for k2, v2 in v.items():
                            s.add(str(v2))
                    elif isinstance(v, list):
                        for item in v:
                            if isinstance(item, dict):
                                for k2, v2 in item.items():
                                    s.add(str(v2))
                            else:
                                s.add(str(item))
                    else:
                        s.add(str(v))
                return s

            pred_set = flat(pred)
            gold_set = flat(d.get('target_attrs', {}))
            tp += len(pred_set & gold_set)
            fp += len(pred_set - gold_set)
            fn += len(gold_set - pred_set)

        p = tp/(tp+fp+1e-9); r = tp/(tp+fn+1e-9)
        f1 = 2*p*r/(p+r+1e-9)
        t2_f1s.append(f1)
        log(f"  Fold{fold+1}: target_attrs F1={f1:.3f} (P={p:.3f} R={r:.3f})")

    avg_t2_f1 = sum(t2_f1s) / N_FOLDS
    log(f"\n=== 任务二 5-fold 平均 ===")
    log(f"  target_attrs F1: {avg_t2_f1:.3f}")

    # 综合
    log(f"\n=== A榜 5-fold 综合 (60% 任务一 + 40% 任务二) ===")
    combined = 0.6 * (avg_e_f1 + avg_r_f1) / 2 + 0.4 * avg_t2_f1
    log(f"  任务一: e={avg_e_f1:.3f} r={avg_r_f1:.3f}")
    log(f"  任务二: {avg_t2_f1:.3f}")
    log(f"  加权综合 F1: {combined:.3f}")


if __name__ == '__main__':
    main()

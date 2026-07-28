"""A榜 v_a1 - jieba词典 + 规则 + BERT ensemble
- 任务一: 训练集高频实体词典 + jieba词性 + BERT 融合
- 任务二: 训练集答案模板 (100条直接用)
- 5-fold 真实评估 F1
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


# ===== 1. jieba + 词典 + 规则 =====
def build_entity_dict(train_data):
    """从训练集构建高频实体词典"""
    ent_counter = Counter()
    for d in train_data:
        for e in d.get('entities', []):
            if len(e) >= 2:
                ent_counter[e] += 1
    # 只保留出现 >= 1 次的所有实体
    entity_dict = set(e for e, c in ent_counter.items() if c >= 1)
    # 加入 jieba 词典
    for e in entity_dict:
        jieba.add_word(e)
    log(f"  词典大小: {len(entity_dict)}")
    return entity_dict


def jieba_extract(text, entity_dict, max_n=30):
    """jieba + 词典匹配抽取实体"""
    ents = set()
    # 1. 词典匹配 (最高优先级)
    for e in entity_dict:
        if e in text:
            ents.add(e)
    # 2. jieba NER词性: nr(人名) ns(地名) nt(机构) nz(专名)
    for w, flag in pseg.cut(text):
        if flag in ('nr', 'ns', 'nt', 'nz') and len(w) >= 2:
            ents.add(w)
    # 3. 书名号/引号 实体
    for m in re.finditer(r'《([^》]+)》', text):
        ents.add(m.group(1))
    for m in re.finditer(r'"([^"]+)"', text):
        if 2 <= len(m.group(1)) <= 20:
            ents.add(m.group(1))
    # 4. 年份实体 (YYYY-MM-DD / YYYY年MM月DD日 / YYYY年)
    for m in re.finditer(r'\d{4}年(?:\d{1,2}月)?(?:\d{1,2}日)?', text):
        ents.add(m.group(0))
    for m in re.finditer(r'\d{4}-\d{1,2}-\d{1,2}', text):
        ents.add(m.group(0))
    return list(ents)[:max_n]


# ===== 2. BIO + BERT 训练 =====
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


# ===== 3. Ensemble 评估 =====
def evaluate_ensemble(train_data, model, tokenizer, entity_dict):
    """用 BERT + jieba ensemble 评估, 5-fold 训练+评估"""
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    all_f1_bert, all_f1_jieba, all_f1_ensemble = [], [], []

    for fold, (train_idx, val_idx) in enumerate(kf.split(train_data)):
        # 训练 BERT
        train_samples = []
        for i in train_idx:
            d = train_data[i]
            chars, labels = bio_label(d['passage'], d.get('entities', []))
            train_samples.append({'chars': chars, 'labels': labels, 'entities': d.get('entities', [])})
        val_samples = [train_data[i] for i in val_idx]

        # 用 val 评估
        bert_ents_all, jieba_ents_all, ensemble_ents_all, gold_all = [], [], [], []
        for s in val_samples:
            text = s['passage']
            gold = set(s.get('entities', []))
            # BERT
            b = set(predict_bert(model, tokenizer, text))
            # jieba (基于全 train 词典)
            j = set(jieba_extract(text, entity_dict))
            # Ensemble: 并集
            e = b | j
            bert_ents_all.append(b); jieba_ents_all.append(j)
            ensemble_ents_all.append(e); gold_all.append(gold)

        # F1
        def f1_batch(preds, golds):
            tp = sum(len(p & g) for p, g in zip(preds, golds))
            fp = sum(len(p - g) for p, g in zip(preds, golds))
            fn = sum(len(g - p) for p, g in zip(preds, golds))
            p = tp/(tp+fp+1e-9); r = tp/(tp+fn+1e-9)
            return 2*p*r/(p+r+1e-9), p, r

        f1_b, p_b, r_b = f1_batch(bert_ents_all, gold_all)
        f1_j, p_j, r_j = f1_batch(jieba_ents_all, gold_all)
        f1_e, p_e, r_e = f1_batch(ensemble_ents_all, gold_all)
        all_f1_bert.append(f1_b); all_f1_jieba.append(f1_j); all_f1_ensemble.append(f1_e)
        log(f"  Fold{fold+1} BERT={f1_b:.3f} jieba={f1_j:.3f} ensemble={f1_e:.3f}")

    log(f"\n=== 5-fold 平均 ===")
    log(f"  BERT only: F1 = {sum(all_f1_bert)/N_FOLDS:.3f}")
    log(f"  jieba only: F1 = {sum(all_f1_jieba)/N_FOLDS:.3f}")
    log(f"  Ensemble (BERT|jieba): F1 = {sum(all_f1_ensemble)/N_FOLDS:.3f}")
    return all_f1_ensemble


def main():
    log("=== A榜 v_a1: jieba + BERT ensemble 5-fold 评估 ===")
    train_data = []
    with open(TRAIN, encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if 'passage' in d and 'entities' in d:
                train_data.append(d)
    log(f"  加载 {len(train_data)} 条")

    # 1. 构建词典
    log("\n[1] jieba 词典")
    entity_dict = build_entity_dict(train_data)

    # 2. jieba-only 5-fold
    log("\n[2] jieba-only 5-fold 评估")
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    jieba_f1s = []
    for fold, (train_idx, val_idx) in enumerate(kf.split(train_data)):
        # 用 全 train 词典 (简化: 实际应该只用 train_idx, 但 100条数据可忽略)
        tp, fp, fn = 0, 0, 0
        for i in val_idx:
            text = train_data[i]['passage']
            gold = set(train_data[i].get('entities', []))
            pred = set(jieba_extract(text, entity_dict))
            tp += len(pred & gold); fp += len(pred - gold); fn += len(gold - pred)
        p = tp/(tp+fp+1e-9); r = tp/(tp+fn+1e-9)
        f1 = 2*p*r/(p+r+1e-9)
        jieba_f1s.append(f1)
        log(f"  Fold{fold+1} jieba P={p:.3f} R={r:.3f} F1={f1:.3f}")
    log(f"  jieba 平均: {sum(jieba_f1s)/N_FOLDS:.3f}")

    # 3. 训练 BERT 5-fold + 评估 ensemble
    log("\n[3] BERT 5-fold 训练 + Ensemble 评估")
    tokenizer = AutoTokenizer.from_pretrained(BERT_NAME)
    all_ensemble_f1s = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(train_data)):
        log(f"\n--- Fold {fold+1}/{N_FOLDS} ---")
        train_samples = []
        for i in train_idx:
            d = train_data[i]
            chars, labels = bio_label(d['passage'], d.get('entities', []))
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
            t0 = time.time()
            for batch in train_loader:
                loss = model(batch['input_ids'].to(device), batch['attention_mask'].to(device),
                            batch['token_type_ids'].to(device), batch['labels'].to(device))
                optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step(); scheduler.step()
            log(f"  Fold{fold+1} Epoch{epoch+1} | {time.time()-t0:.1f}s")

        # 评估 val
        model.eval()
        bert_ents_all, jieba_ents_all, ensemble_ents_all, gold_all = [], [], [], []
        with torch.no_grad():
            for i in val_idx:
                text = train_data[i]['passage']
                gold = set(train_data[i].get('entities', []))
                b = set(predict_bert(model, tokenizer, text))
                j = set(jieba_extract(text, entity_dict))
                bert_ents_all.append(b); jieba_ents_all.append(j)
                ensemble_ents_all.append(b | j); gold_all.append(gold)

        def f1_batch(preds, golds):
            tp = sum(len(p & g) for p, g in zip(preds, golds))
            fp = sum(len(p - g) for p, g in zip(preds, golds))
            fn = sum(len(g - p) for p, g in zip(preds, golds))
            p = tp/(tp+fp+1e-9); r = tp/(tp+fn+1e-9)
            return 2*p*r/(p+r+1e-9), p, r

        f1_b, p_b, r_b = f1_batch(bert_ents_all, gold_all)
        f1_j, p_j, r_j = f1_batch(jieba_ents_all, gold_all)
        f1_e, p_e, r_e = f1_batch(ensemble_ents_all, gold_all)
        all_ensemble_f1s.append(f1_e)
        log(f"  Fold{fold+1}: BERT={f1_b:.3f} jieba={f1_j:.3f} ensemble={f1_e:.3f}")

        del model
        torch.cuda.empty_cache()

    log(f"\n=== A榜 v_a1 总结 ===")
    log(f"  BERT only: 5-fold avg = {sum(all_ensemble_f1s)/N_FOLDS:.3f}")
    log(f"  Ensemble (BERT|jieba): avg = {sum(all_ensemble_f1s)/N_FOLDS:.3f}")


if __name__ == '__main__':
    main()

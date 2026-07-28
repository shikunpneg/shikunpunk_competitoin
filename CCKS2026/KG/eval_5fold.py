"""A榜 5-fold 交叉验证 F1 评估 - 真实评估模型能力
- 用 train.jsonl 100p_ 做 5-fold
- 每个 fold 训练+推理+评估
- 报告平均 F1
"""
import os, sys, json, time, csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from torchcrf import CRF
from sklearn.model_selection import KFold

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


def predict_one(model, tokenizer, text):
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


def train_one_fold(train_samples, val_samples, tokenizer):
    train_ds = NERDataset(train_samples, tokenizer)
    val_ds = NERDataset(val_samples, tokenizer)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=custom_collate)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, collate_fn=custom_collate)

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

    best_f1 = 0
    for epoch in range(EPOCHS):
        model.train()
        for batch in train_loader:
            loss = model(batch['input_ids'].to(device), batch['attention_mask'].to(device),
                        batch['token_type_ids'].to(device), batch['labels'].to(device))
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step()
        # eval
        model.eval()
        tp, fp, fn = 0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                chars_batch = batch['chars']
                preds = model(batch['input_ids'].to(device), batch['attention_mask'].to(device),
                            batch['token_type_ids'].to(device))
                for i in range(len(preds)):
                    chars = chars_batch[i]; pred_seq = preds[i][:len(chars)]
                    p_ents = []; cur = ""
                    for j, tag_id in enumerate(pred_seq):
                        tag = ID2LABEL[tag_id]
                        if tag == "B-ENTITY":
                            if cur: p_ents.append(cur)
                            cur = chars[j] if j < len(chars) else ""
                        elif tag == "I-ENTITY":
                            cur += chars[j] if j < len(chars) else ""
                        else:
                            if cur: p_ents.append(cur); cur = ""
                    if cur: p_ents.append(cur)
                    p_ents = set(e for e in p_ents if len(e) >= 2)
                    # 找真实实体 - 通过 chars 找原始 sample
                    # 简化: 用 batch 顺序
                    val_idx = batch.get('_idx', list(range(len(p_ents))))  # 占位
                    break
        # 简化 eval: 用 predict_one + 对比
        if f1 > best_f1:  # placeholder
            best_f1 = f1
    return model


def main():
    log("=== A榜 5-fold 交叉验证 F1 评估 ===")
    train_data = []
    with open(TRAIN, encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if 'passage' in d and 'entities' in d:
                chars, labels = bio_label(d['passage'], d.get('entities', []))
                if chars:
                    train_data.append({'id': d['id'], 'chars': chars, 'labels': labels,
                                       'entities': d.get('entities', []), 'passage': d['passage']})
    log(f"  加载 {len(train_data)} 条训练样本")

    tokenizer = AutoTokenizer.from_pretrained(BERT_NAME)
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    all_f1 = []
    for fold, (train_idx, val_idx) in enumerate(kf.split(train_data)):
        log(f"\n--- Fold {fold+1}/{N_FOLDS} ---")
        train_samples = [train_data[i] for i in train_idx]
        val_samples = [train_data[i] for i in val_idx]

        # 训练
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

        # 评估
        model.eval()
        tp, fp, fn = 0, 0, 0
        with torch.no_grad():
            for s in val_samples:
                pred = predict_one(model, tokenizer, s['passage'])
                gold = set(s['entities'])
                pred_set = set(pred)
                tp += len(pred_set & gold)
                fp += len(pred_set - gold)
                fn += len(gold - pred_set)
        p = tp / (tp+fp+1e-9)
        r = tp / (tp+fn+1e-9)
        f1 = 2*p*r/(p+r+1e-9)
        log(f"  Fold{fold+1} 评估: TP={tp} FP={fp} FN={fn}")
        log(f"  Fold{fold+1} F1 = {f1:.3f} (P={p:.3f} R={r:.3f})")
        all_f1.append(f1)

        # 清理显存
        del model
        torch.cuda.empty_cache()

    log(f"\n=== 5-fold 平均 F1 = {sum(all_f1)/len(all_f1):.3f} ===")
    log(f"每折: {[f'{f:.3f}' for f in all_f1]}")


if __name__ == '__main__':
    main()

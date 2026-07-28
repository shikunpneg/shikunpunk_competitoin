"""v3.0 BERT+CRF 训练脚本 - 修复evaluate，char级F1
数据: dataset-b/dataset/train.jsonl (100条)
输出: models/bert_crf_ner/v30_model.pt
"""
import os, sys, json, re, time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from torchcrf import CRF
import numpy as np
import random

BASE = r"E:\ccks\KG"
TRAIN_PATH = f"{BASE}/dataset-b/dataset/train.jsonl"
MODEL_DIR = f"{BASE}/models/bert_crf_ner"
os.makedirs(MODEL_DIR, exist_ok=True)

BERT_NAME = "bert-base-chinese"
MAX_LEN = 256
BATCH_SIZE = 8
EPOCHS = 5
LR_BERT = 3e-5
LR_HEAD = 1e-3
WARMUP = 0.1
SEED = 42

LABEL2ID = {"O": 0, "B-ENTITY": 1, "I-ENTITY": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
NUM_LABELS = len(LABEL2ID)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Device] {device}", flush=True)

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


def find_span(text, entity):
    spans = []
    start = 0
    while True:
        idx = text.find(entity, start)
        if idx == -1: break
        spans.append((idx, idx + len(entity)))
        start = idx + 1
    return spans


def bio_label(text, entities):
    chars = list(text)
    labels = ["O"] * len(chars)
    sorted_ents = sorted(entities, key=len, reverse=True)
    used = [False] * len(chars)
    for ent in sorted_ents:
        if not ent or len(ent) < 2: continue
        for start, end in find_span(text, ent):
            if any(used[i] for i in range(start, end)): continue
            if end > len(chars): continue
            labels[start] = "B-ENTITY"
            for i in range(start+1, end):
                labels[i] = "I-ENTITY"
                used[i] = True
            used[start] = True
    return chars, labels


def load_train_data():
    samples = []
    with open(TRAIN_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            d = json.loads(line.strip())
            if 'passage' in d:
                chars, labels = bio_label(d['passage'], d.get('entities', []))
                if len(chars) > 0:
                    samples.append({
                        'id': d['id'],
                        'chars': chars,
                        'labels': labels,
                        'entities': d.get('entities', []),
                        'passage': d['passage']
                    })
    print(f"[Data] 加载 {len(samples)} 条训练样本", flush=True)
    return samples


class NERDataset(Dataset):
    def __init__(self, samples, tokenizer, max_len=MAX_LEN):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        chars = s['chars'][:self.max_len-2]
        labels = s['labels'][:self.max_len-2]

        encode = self.tokenizer(
            chars, is_split_into_words=True, return_tensors='pt',
            padding='max_length', truncation=True, max_length=self.max_len
        )

        word_ids = encode.word_ids(0)
        aligned_labels = []
        prev_word = None
        for wid in word_ids:
            if wid is None:
                aligned_labels.append(-100)
            elif wid != prev_word:
                aligned_labels.append(LABEL2ID[labels[wid]])
            else:
                aligned_labels.append(-100)
            prev_word = wid

        return {
            'input_ids': encode['input_ids'].squeeze(0),
            'attention_mask': encode['attention_mask'].squeeze(0),
            'token_type_ids': encode.get('token_type_ids', torch.zeros_like(encode['input_ids'])).squeeze(0),
            'labels': torch.tensor(aligned_labels, dtype=torch.long),
            'chars': chars
        }


def custom_collate(batch):
    return {
        'input_ids': torch.stack([b['input_ids'] for b in batch]),
        'attention_mask': torch.stack([b['attention_mask'] for b in batch]),
        'token_type_ids': torch.stack([b['token_type_ids'] for b in batch]),
        'labels': torch.stack([b['labels'] for b in batch]),
        'chars': [b['chars'] for b in batch],
    }


class BertCRFModel(nn.Module):
    def __init__(self, bert_name, num_labels):
        super().__init__()
        self.bert = AutoModel.from_pretrained(bert_name)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
        self.crf = CRF(num_labels, batch_first=True)

    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None):
        kw = {'input_ids': input_ids, 'attention_mask': attention_mask}
        if token_type_ids is not None:
            kw['token_type_ids'] = token_type_ids
        out = self.bert(**kw)
        seq = self.dropout(out[0])
        emissions = self.classifier(seq)
        mask = attention_mask.bool()
        if labels is not None:
            crf_labels = labels.clone()
            crf_labels[labels == -100] = 0
            loss = -self.crf(emissions, crf_labels, mask=mask)
            return loss
        else:
            pred = self.crf.decode(emissions, mask=mask)
            return pred


def evaluate(model, loader, samples):
    model.eval()
    tp, fp, fn = 0, 0, 0
    sample_iter = iter(samples)
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            token_type_ids = batch['token_type_ids'].to(device)
            chars_batch = batch['chars']

            preds = model(input_ids, attention_mask, token_type_ids)

            for i in range(len(preds)):
                try:
                    s = next(sample_iter)
                except StopIteration:
                    s = None
                true_ents = set(s['entities']) if s else set()
                chars = chars_batch[i]
                pred_seq = preds[i][:len(chars)]

                pred_ents = []
                cur = ""
                for j, tag_id in enumerate(pred_seq):
                    tag = ID2LABEL[tag_id]
                    if tag == "B-ENTITY":
                        if cur: pred_ents.append(cur)
                        cur = chars[j] if j < len(chars) else ""
                    elif tag == "I-ENTITY":
                        cur += chars[j] if j < len(chars) else ""
                    else:
                        if cur: pred_ents.append(cur); cur = ""
                if cur: pred_ents.append(cur)

                pred_ents_set = set([e for e in pred_ents if len(e) >= 2])
                tp += len(pred_ents_set & true_ents)
                fp += len(pred_ents_set - true_ents)
                fn += len(true_ents - pred_ents_set)

    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    return precision, recall, f1


def train():
    print(f"\n=== v3.0 BERT+CRF 训练 (修复evaluate) ===", flush=True)
    samples = load_train_data()
    np.random.seed(SEED)
    idx = np.random.permutation(len(samples))
    split = int(len(samples) * 0.8)
    train_samples = [samples[i] for i in idx[:split]]
    val_samples = [samples[i] for i in idx[split:]]
    print(f"  训练: {len(train_samples)}, 验证: {len(val_samples)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BERT_NAME)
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
        optimizer, num_warmup_steps=int(total_steps*WARMUP), num_training_steps=total_steps
    )

    best_val_f1 = 0
    for epoch in range(EPOCHS):
        model.train()
        t0 = time.time()
        total_loss = 0
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            token_type_ids = batch['token_type_ids'].to(device)
            labels = batch['labels'].to(device)
            loss = model(input_ids, attention_mask, token_type_ids, labels)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        p, r, f1 = evaluate(model, val_loader, val_samples)
        elapsed = time.time() - t0
        print(f"  Epoch {epoch+1}/{EPOCHS} | loss={total_loss/len(train_loader):.4f} | val P={p:.3f} R={r:.3f} F1={f1:.3f} | {elapsed:.1f}s", flush=True)

        if f1 > best_val_f1:
            best_val_f1 = f1
            torch.save({
                'model_state': model.state_dict(),
                'config': {'bert_name': BERT_NAME, 'max_len': MAX_LEN, 'label2id': LABEL2ID, 'best_val_f1': f1}
            }, f"{MODEL_DIR}/v30_model.pt")
            print(f"    -> Saved v30_model (F1={f1:.3f})", flush=True)

    with open(f"{MODEL_DIR}/v30_config.json", 'w', encoding='utf-8') as f:
        json.dump({
            'bert_name': BERT_NAME,
            'max_len': MAX_LEN,
            'label2id': LABEL2ID,
            'best_val_f1': best_val_f1,
            'num_train': len(train_samples),
            'num_val': len(val_samples)
        }, f, indent=2, ensure_ascii=False)

    print(f"\n[Done] 最佳验证F1: {best_val_f1:.3f}", flush=True)
    print(f"  模型: {MODEL_DIR}/v30_model.pt", flush=True)


if __name__ == '__main__':
    train()

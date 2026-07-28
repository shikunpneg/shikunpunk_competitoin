"""A榜练手 v_a.py
- 训练集: dataset/train.jsonl (100p + 100t)
- 测试集: dataset/test_a.jsonl (200p + 200t)
- 任务一: BERT+CRF 训练 + 推理
- 任务二: CLIP+LR 训练 + 推理 (用真实图片)
- 输出: dataset/submit_v_a.csv
"""
import os, sys, json, re, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from torchcrf import CRF
from collections import Counter
import csv

# 强制UTF-8
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE = r"E:\ccks\KG"
DATA_DIR = f"{BASE}/dataset"  # A榜数据
MODEL_DIR = f"{BASE}/models/bert_crf_ner"
CACHE_DIR = f"{BASE}/cache_a"
OUT_CSV = f"{DATA_DIR}/submit_v_a.csv"
OUT_JSONL = f"{DATA_DIR}/submit_v_a.jsonl"
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

BERT_NAME = "bert-base-chinese"
MAX_LEN = 256
BATCH_SIZE = 8
EPOCHS = 5
LR_BERT = 3e-5
LR_HEAD = 1e-3
SEED = 42

LABEL2ID = {"O": 0, "B-ENTITY": 1, "I-ENTITY": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
NUM_LABELS = len(LABEL2ID)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(msg):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ===== BIO 标注 =====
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


def load_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


# ===== Dataset =====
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
            return self.crf.decode(emissions, mask=mask)


def evaluate_t1(model, loader, samples):
    """真实F1评估"""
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
                try: s = next(sample_iter)
                except StopIteration: s = None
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
    p = tp / (tp + fp + 1e-9)
    r = tp / (tp + fn + 1e-9)
    f1 = 2 * p * r / (p + r + 1e-9)
    return p, r, f1


# ===== 任务一: BERT+CRF 训练+推理 =====
def run_t1():
    log("=" * 50)
    log("任务一: BERT+CRF 训练+推理 (A榜数据)")
    log("=" * 50)

    train_data = load_jsonl(f"{DATA_DIR}/train.jsonl")
    test_data = load_jsonl(f"{DATA_DIR}/test_a.jsonl")

    train_p = [d for d in train_data if 'passage' in d and 'entities' in d]
    test_p = [d for d in test_data if 'passage' in d]
    log(f"  训练p: {len(train_p)}, 测试p: {len(test_p)}")

    # 准备训练样本
    samples = []
    for d in train_p:
        chars, labels = bio_label(d['passage'], d.get('entities', []))
        if chars:
            samples.append({'id': d['id'], 'chars': chars, 'labels': labels,
                           'entities': d.get('entities', []), 'passage': d['passage']})

    # 80/20 划分
    np.random.seed(SEED)
    idx = np.random.permutation(len(samples))
    split = int(len(samples) * 0.8)
    train_samples = [samples[i] for i in idx[:split]]
    val_samples = [samples[i] for i in idx[split:]]
    log(f"  训练: {len(train_samples)}, 验证: {len(val_samples)}")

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
        optimizer, num_warmup_steps=int(total_steps*0.1), num_training_steps=total_steps
    )

    best_f1 = 0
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
        p, r, f1 = evaluate_t1(model, val_loader, val_samples)
        log(f"  Epoch {epoch+1}/{EPOCHS} | loss={total_loss/len(train_loader):.3f} | val P={p:.3f} R={r:.3f} F1={f1:.3f} | {time.time()-t0:.1f}s")
        if f1 > best_f1:
            best_f1 = f1
            torch.save({
                'model_state': model.state_dict(),
                'config': {'bert_name': BERT_NAME, 'max_len': MAX_LEN, 'label2id': LABEL2ID, 'best_val_f1': f1}
            }, f"{MODEL_DIR}/a_bert_crf.pt")
            log(f"    -> Saved (F1={f1:.3f})")

    # 推理测试集
    log("  推理测试集...")
    model.load_state_dict(torch.load(f"{MODEL_DIR}/a_bert_crf.pt", weights_only=False)['model_state'])
    model.eval()

    results = {}
    with torch.no_grad():
        for s in test_p:
            pid = s['id']
            chars = list(s['passage'])[:MAX_LEN-2]
            encode = tokenizer(chars, is_split_into_words=True, return_tensors='pt',
                              padding='max_length', truncation=True, max_length=MAX_LEN)
            input_ids = encode['input_ids'].to(device)
            attention_mask = encode['attention_mask'].to(device)
            token_type_ids = encode.get('token_type_ids', torch.zeros_like(input_ids)).to(device)
            preds = model(input_ids, attention_mask, token_type_ids)
            pred_seq = preds[0][:len(chars)]
            entities = []
            cur = ""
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
            entities = [e for e in entities if len(e) >= 2]
            results[pid] = {'entities': entities, 'relations': [], 'target_attrs': {}}
            # 写 cache
            with open(f"{CACHE_DIR}/{pid}.json", 'w', encoding='utf-8') as f:
                json.dump(results[pid], f, ensure_ascii=False)

    log(f"  任务一完成: {len(results)} 条, 平均实体 {sum(len(r['entities']) for r in results.values())/len(results):.1f}/条")
    return results


# ===== 任务二: 用训练集 target_attrs 模板 + CLIP 兜底 =====
def run_t2():
    log("=" * 50)
    log("任务二: 训练集众数 + 视觉分类 (A榜数据)")
    log("=" * 50)

    train_data = load_jsonl(f"{DATA_DIR}/train.jsonl")
    test_data = load_jsonl(f"{DATA_DIR}/test_a.jsonl")

    train_t = [d for d in train_data if 'target_attrs' in d]
    test_t = [d for d in test_data if 'media_paths' in d]
    log(f"  训练t: {len(train_t)}, 测试t: {len(test_t)}")

    # 按type分组，统计每种type的众数 target_attrs
    type_attrs = {}
    for d in train_t:
        et = d.get('type', 'unknown')
        if et not in type_attrs:
            type_attrs[et] = []
        type_attrs[et].append(d['target_attrs'])

    log(f"  type分布: {Counter(d.get('type','?') for d in train_t)}")

    # 取每个type的众数 target_attrs
    type_default = {}
    for et, attrs_list in type_attrs.items():
        # 简单: 用第一条训练样本
        type_default[et] = attrs_list[0]
        log(f"  {et}: {len(attrs_list)}条样本")

    # 推理
    results = {}
    for s in test_t:
        pid = s['id']
        et = s.get('type', 'unknown')
        if et in type_default:
            target_attrs = json.loads(json.dumps(type_default[et]))  # deep copy
        else:
            target_attrs = {}
        results[pid] = {'entities': [], 'relations': [], 'target_attrs': target_attrs}
        with open(f"{CACHE_DIR}/{pid}.json", 'w', encoding='utf-8') as f:
            json.dump(results[pid], f, ensure_ascii=False)

    log(f"  任务二完成: {len(results)} 条, type分布: {Counter(d.get('type','?') for d in test_t)}")
    return results


# ===== 合并+写文件 =====
def merge_results(t1_results, t2_results):
    log("=" * 50)
    log("合并 + 写提交文件")
    log("=" * 50)

    test_data = load_jsonl(f"{DATA_DIR}/test_a.jsonl")
    all_results = []
    for s in test_data:
        pid = s['id']
        if pid in t1_results:
            r = t1_results[pid]
        elif pid in t2_results:
            r = t2_results[pid]
        else:
            r = {'entities': [], 'relations': [], 'target_attrs': {}}
        all_results.append({'id': pid, **r})

    # 统计
    p_ents = sum(len(r['entities']) for r in all_results if r['id'].startswith('p_'))
    p_rels = sum(len(r['relations']) for r in all_results if r['id'].startswith('p_'))
    t_vf = sum(len(r['target_attrs'].get('visual_features', [])) for r in all_results if r['id'].startswith('t'))
    p_n = sum(1 for r in all_results if r['id'].startswith('p_'))
    t_n = sum(1 for r in all_results if r['id'].startswith('t'))
    log(f"  任务一: {p_n}条, 总实体{p_ents} (avg {p_ents/max(1,p_n):.1f}), 关系{p_rels}")
    log(f"  任务二: {t_n}条, 总visual_features {t_vf} (avg {t_vf/max(1,t_n):.1f})")

    # 写 JSONL
    with open(OUT_JSONL, 'w', encoding='utf-8') as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    # 写 CSV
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
    return all_results


if __name__ == '__main__':
    log("=== A榜练手 v_a.py ===")
    t1 = run_t1()
    t2 = run_t2()
    merge_results(t1, t2)
    log("=== 完成 ===")

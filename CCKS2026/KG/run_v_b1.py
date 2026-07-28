"""B榜 v_b1 - 用 A+B 合并训练数据 (200条) 提升 BERT 实体抽取
- 任务一: A榜 100 p + B榜 100 p = 200 p 训练 BERT+CRF + jieba
- 任务一 relations: v_a2 LLM few-shot
- 任务二: B榜 200 t 推理 (训练集 = A 100 t + 已有 cache)
"""
import os, sys, json, re, csv, time
import requests
import jieba
import jieba.posseg as pseg
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from torchcrf import CRF
from collections import Counter

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE = r"E:\ccks\KG"
DATA_A = f"{BASE}/dataset"
DATA_B = f"{BASE}/dataset-b/dataset"
MODEL_DIR = f"{BASE}/models/bert_crf_ner"
CACHE = f"{BASE}/cache_b_v_b1"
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
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def jieba_entities(text, dict_set, max_n=30):
    ents = set()
    for e in dict_set:
        if e in text and len(e) >= 2: ents.add(e)
    for w, flag in pseg.cut(text):
        if flag in ('nr', 'ns', 'nt', 'nz') and len(w) >= 2: ents.add(w)
    for m in re.finditer(r'《([^》]+)》', text): ents.add(m.group(1))
    for m in re.finditer(r'\d{4}年(?:\d{1,2}月)?(?:\d{1,2}日)?', text): ents.add(m.group(0))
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


# Few-shot prompt
FEW_SHOT = [
    {"text": "金沙遗址是四川省继三星堆之后...", "entities": ["成都金沙遗址", "四川省", "三星堆"],
     "relations": [{"subject": "成都金沙遗址", "description": "所处的省份是", "object": "四川省"}]},
    {"text": "吕不韦帮助为质于赵国...", "entities": ["吕不韦", "子楚", "赵国", "秦国"],
     "relations": [{"subject": "子楚", "description": "为质于", "object": "赵国"}]},
    {"text": "徽派建筑以白墙黛瓦为特征...", "entities": ["徽派建筑", "白墙黛瓦"],
     "relations": [{"subject": "徽派建筑", "description": "以白墙黛瓦为特征", "object": "白墙黛瓦"}]}
]
FS = "\n".join([f"[示例{i+1}]\n文本: {ex['text'][:150]}...\n实体: {'、'.join(ex['entities'])}\n关系: {json.dumps(ex['relations'], ensure_ascii=False)}\n" for i, ex in enumerate(FEW_SHOT)])


def llm_relations(text, entities, max_retries=2):
    if not entities or len(entities) < 2: return []
    if len(entities) > 25: entities = entities[:25]
    ents_q = ", ".join([f'"{e}"' for e in entities])
    prompt = f"""你是知识图谱专家。抽取文本中实体之间的关系，输出严格 JSON。
要求: subject/object 必须从给定实体列表选；至少15个关系。
格式: {{"relations": [{{"subject":"...", "description":"...", "object":"..."}}]}}
示例: {FS}
实体: [{ents_q}]
文本: {text[:1500]}
直接输出 JSON。"""
    for _ in range(max_retries):
        try:
            r = requests.post("http://localhost:11434/api/generate",
                              json={"model": "qwen2.5:3b", "prompt": prompt, "stream": False,
                                    "options": {"temperature": 0.1, "num_predict": 2000}},
                              timeout=90)
            resp = r.json().get('response', '')
            if not resp: continue
            resp = re.sub(r'^```(?:json)?\s*', '', resp.strip(), flags=re.MULTILINE)
            resp = re.sub(r'\s*```\s*$', '', resp, flags=re.MULTILINE)
            m = re.search(r'\{[\s\S]*\}', resp)
            if m:
                d = json.loads(m.group())
                rels = d.get('relations', [])
                ent_set = set(entities)
                clean = []
                for rel in rels:
                    s = rel.get('subject', '').strip()
                    o = rel.get('object', '').strip()
                    desc = rel.get('description', '').strip()
                    if s in ent_set and o in ent_set and desc and s != o:
                        clean.append({'subject': s, 'description': desc, 'object': o})
                if clean: return clean
        except: time.sleep(0.5)
    return []


def main():
    print("=== B榜 v_b1: A+B 合并训练 (200条) ===", flush=True)
    # 加载 A 训练
    a_train = []
    with open(f"{DATA_A}/train.jsonl", encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if d: a_train.append(d)
    # 加载 B 训练
    b_train = []
    with open(f"{DATA_B}/train.jsonl", encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if d: b_train.append(d)
    # 加载 B 测试
    b_test = []
    with open(f"{DATA_B}/test_b.jsonl", encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if d: b_test.append(d)
    print(f"  A 训练: {len(a_train)}, B 训练: {len(b_train)}, B 测试: {len(b_test)}", flush=True)

    # 合并任务一训练 (A 100 p + B 100 p = 200 p)
    a_p = [d for d in a_train if 'passage' in d and 'entities' in d]
    b_p = [d for d in b_train if 'passage' in d and 'entities' in d]
    p_train = a_p + b_p
    print(f"  合并任务一: {len(p_train)} 条", flush=True)

    # 词典
    entity_dict = set()
    for d in p_train:
        for e in d.get('entities', []):
            if len(e) >= 2: entity_dict.add(e)
    for e in entity_dict: jieba.add_word(e)
    print(f"  词典: {len(entity_dict)}", flush=True)

    # 任务二众数 (B 训练无 target_attrs, 用 A 100 t)
    a_t = [d for d in a_train if 'target_attrs' in d]
    type_default = {}
    for d in a_t:
        et = d.get('type', 'unknown')
        if et not in type_default: type_default[et] = d.get('target_attrs', {})
    print(f"  任务二众数 type: {list(type_default.keys())}", flush=True)

    # BERT 训练
    print("\n--- BERT 训练 (200条, 3 epoch) ---", flush=True)
    samples = []
    for d in p_train:
        chars, labels = bio_label(d['passage'], d.get('entities', []))
        if chars: samples.append({'chars': chars, 'labels': labels, 'entities': d.get('entities', [])})

    tokenizer = AutoTokenizer.from_pretrained(BERT_NAME)
    ds = NERDataset(samples, tokenizer)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=custom_collate)
    model = BertCRFModel(BERT_NAME, 3).to(device)
    bert_params = list(model.bert.parameters())
    head_params = list(model.classifier.parameters()) + list(model.crf.parameters())
    optimizer = torch.optim.AdamW([
        {'params': bert_params, 'lr': LR_BERT},
        {'params': head_params, 'lr': LR_HEAD}
    ])
    total_steps = len(loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps*0.1), num_training_steps=total_steps)

    for epoch in range(EPOCHS):
        model.train()
        t0 = time.time()
        for batch in loader:
            loss = model(batch['input_ids'].to(device), batch['attention_mask'].to(device),
                        batch['token_type_ids'].to(device), batch['labels'].to(device))
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step()
        print(f"  Epoch {epoch+1}/{EPOCHS} | {time.time()-t0:.1f}s", flush=True)
    torch.save(model.state_dict(), f"{MODEL_DIR}/b1_bert_crf.pt")

    # 任务一推理
    print("\n--- 任务一推理 (B榜 200 p_) ---", flush=True)
    p_test = [d for d in b_test if 'passage' in d]
    t_test = [d for d in b_test if 'media_paths' in d]
    p_results = {}
    for i, s in enumerate(p_test):
        pid = s['id']
        text = s['passage']
        b_ents = set(predict_bert(model, tokenizer, text))
        j_ents = set(jieba_entities(text, entity_dict))
        entities = list(b_ents | j_ents)
        relations = llm_relations(text, entities)
        p_results[pid] = {'entities': entities, 'relations': relations, 'target_attrs': {}}
        with open(f"{CACHE}/{pid}.json", 'w', encoding='utf-8') as f:
            json.dump(p_results[pid], f, ensure_ascii=False)
        if (i+1) % 20 == 0 or i < 5:
            print(f"  [{i+1}/{len(p_test)}] {pid}: {len(entities)} ents, {len(relations)} rels", flush=True)

    # 任务二推理
    print("\n--- 任务二 (训练集众数) ---", flush=True)
    t_results = {}
    for s in t_test:
        pid = s['id']
        et = s.get('type', 'unknown')
        attrs = type_default.get(et, list(type_default.values())[0] if type_default else {})
        attrs = json.loads(json.dumps(attrs)) if attrs else {}
        t_results[pid] = {'entities': [], 'relations': [], 'target_attrs': attrs}
        with open(f"{CACHE}/{pid}.json", 'w', encoding='utf-8') as f:
            json.dump(t_results[pid], f, ensure_ascii=False)

    # 合并+写文件
    all_results = []
    for s in b_test:
        pid = s['id']
        r = p_results.get(pid) or t_results.get(pid) or {'entities': [], 'relations': [], 'target_attrs': {}}
        all_results.append({'id': pid, **r})

    p_ents = sum(len(r['entities']) for r in all_results if r['id'].startswith('p_'))
    p_rels = sum(len(r['relations']) for r in all_results if r['id'].startswith('p_'))
    t_vf = sum(len(r['target_attrs'].get('visual_features', [])) for r in all_results if r['id'].startswith('t'))
    print(f"\n  任务一: 实体{p_ents} (avg {p_ents/max(1,len(p_test)):.1f}), 关系{p_rels} (avg {p_rels/max(1,len(p_test)):.1f})", flush=True)
    print(f"  任务二: vf {t_vf} (avg {t_vf/max(1,len(t_test)):.1f})", flush=True)

    OUT_CSV = f"{DATA_B}/submit_v_b1.csv"
    OUT_JSONL = f"{DATA_B}/submit_v_b1.jsonl"
    with open(OUT_JSONL, 'w', encoding='utf-8') as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(OUT_CSV, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(['id', 'entities', 'relations', 'target_attrs'])
        for r in all_results:
            w.writerow([r['id'], json.dumps(r['entities'], ensure_ascii=False),
                       json.dumps(r['relations'], ensure_ascii=False),
                       json.dumps(r['target_attrs'], ensure_ascii=False)])
    print(f"\n  输出: {OUT_CSV}", flush=True)


if __name__ == '__main__':
    main()

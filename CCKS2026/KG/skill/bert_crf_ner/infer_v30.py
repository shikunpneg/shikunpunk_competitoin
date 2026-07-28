"""v3.0 BERT+CRF 推理 - 替换 v1.0 cache 的 entities
输入: models/bert_crf_ner/v30_model.pt
数据: dataset-b/dataset/test_b.jsonl (200条 passage)
输出: cache_b_v30/p_xxx.json (entities 列表)
"""
import os, sys, json
import torch
from transformers import AutoTokenizer
sys.path.insert(0, r'E:\ccks\KG\skill\bert_crf_ner')
from train_v30 import BertCRFModel, LABEL2ID, ID2LABEL, MAX_LEN  # noqa

BASE = r"E:\ccks\KG"
TEST_PATH = f"{BASE}/dataset-b/dataset/test_b.jsonl"
MODEL_DIR = f"{BASE}/models/bert_crf_ner"
OUT_DIR = f"{BASE}/cache_b_v30"
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict(model, tokenizer, text, max_len=MAX_LEN):
    chars = list(text)[:max_len-2]
    encode = tokenizer(chars, is_split_into_words=True, return_tensors='pt',
                       padding='max_length', truncation=True, max_length=max_len)
    input_ids = encode['input_ids'].to(device)
    attention_mask = encode['attention_mask'].to(device)
    token_type_ids = encode.get('token_type_ids', torch.zeros_like(input_ids)).to(device)

    with torch.no_grad():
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
    return [e for e in entities if len(e) >= 2]


def main():
    ckpt = torch.load(f"{MODEL_DIR}/v30_model.pt", map_location=device, weights_only=False)
    config = ckpt['config']
    tokenizer = AutoTokenizer.from_pretrained(config['bert_name'])
    model = BertCRFModel(config['bert_name'], len(LABEL2ID)).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    print(f"[Model] 加载 v30 CRF, F1={ckpt.get('config',{}).get('best_val_f1','?')}", flush=True)

    test = []
    with open(TEST_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            d = json.loads(line.strip())
            if 'passage' in d:
                test.append(d)
    print(f"[Data] 测试集 {len(test)} 条", flush=True)

    print(f"\n=== 任务一 v3.0: BERT+CRF 推理 ===", flush=True)
    total_e = 0
    for i, s in enumerate(test):
        pid = s['id']
        cf = f"{OUT_DIR}/{pid}.json"
        # 读 v1.0 cache 的 relations
        v10 = f"{BASE}/cache_b_v10/{pid}.json"
        relations = []
        if os.path.exists(v10):
            try:
                with open(v10, 'r', encoding='utf-8') as f:
                    d = json.load(f)
                relations = d.get('relations', [])
            except: pass
        try:
            entities = predict(model, tokenizer, s['passage'])
            with open(cf, 'w', encoding='utf-8') as f:
                json.dump({'entities': entities, 'relations': relations}, f, ensure_ascii=False)
            total_e += len(entities)
        except Exception as e:
            print(f"  [err] {pid}: {e}", flush=True)
            with open(cf, 'w', encoding='utf-8') as f:
                json.dump({'entities': [], 'relations': relations}, f, ensure_ascii=False)
        if (i+1) % 20 == 0 or i < 5:
            print(f"  [{i+1}/{len(test)}] {pid}: {len(entities)} entities, {len(relations)} relations", flush=True)

    print(f"\n[Done] 推理完成, 总实体 {total_e} (avg {total_e/len(test):.1f})", flush=True)
    print(f"  缓存: {OUT_DIR}", flush=True)


if __name__ == '__main__':
    main()

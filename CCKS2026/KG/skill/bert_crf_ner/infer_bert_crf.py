"""B榜 任务一 v2.0 - BERT+CRF NER 推理脚本

输入: models/bert_crf_ner/best_model.pt
数据: dataset-b/dataset/test_b.jsonl (200条 passage)
输出: cache_b_v20/p_xxx.json (entities列表)
"""
import os, sys, json, re
import torch
from transformers import AutoTokenizer
sys.path.insert(0, r'E:\ccks\KG\skill\bert_crf_ner')
from train_bert_crf import BertCRFModel, LABEL2ID, ID2LABEL, MAX_LEN  # noqa

BASE = r"E:\ccks\KG"
TEST_PATH = f"{BASE}/dataset-b/dataset/test_b.jsonl"
MODEL_DIR = f"{BASE}/models/bert_crf_ner"
OUT_DIR = f"{BASE}/cache_b_v20"
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict(model, tokenizer, text, max_len=MAX_LEN):
    """对单条文本预测实体列表"""
    chars = list(text)[:max_len-2]
    encode = tokenizer(chars, is_split_into_words=True, return_tensors='pt',
                       padding='max_length', truncation=True, max_length=max_len)
    input_ids = encode['input_ids'].to(device)
    attention_mask = encode['attention_mask'].to(device)
    token_type_ids = encode.get('token_type_ids', torch.zeros_like(input_ids)).to(device)

    with torch.no_grad():
        preds = model(input_ids, attention_mask, token_type_ids)

    # 还原实体: 第一个token的预测作为该字的标签
    pred_tags = preds[0]  # [seq_len]
    word_ids = encode.word_ids(0)
    char_tags = {}
    for tok_idx, wid in enumerate(word_ids):
        if wid is None: continue
        if wid not in char_tags:  # 取第一个token
            char_tags[wid] = ID2LABEL[pred_tags[tok_idx]]

    # 还原实体
    entities = []
    cur = ""
    for i, ch in enumerate(chars):
        tag = char_tags.get(i, "O")
        if tag == "B-ENTITY":
            if cur: entities.append(cur)
            cur = ch
        elif tag == "I-ENTITY":
            cur += ch
        else:
            if cur: entities.append(cur); cur = ""
    if cur: entities.append(cur)
    return entities


def main():
    # 1. 加载模型
    ckpt = torch.load(f"{MODEL_DIR}/best_model.pt", map_location=device, weights_only=False)
    config = ckpt['config']
    tokenizer = AutoTokenizer.from_pretrained(config['bert_name'])
    model = BertCRFModel(config['bert_name'], len(LABEL2ID)).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    print(f"[Model] 加载 {config['bert_name']} CRF, F1={ckpt.get('best_val_f1','?')}", flush=True)

    # 2. 加载测试集
    test = []
    with open(TEST_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            d = json.loads(line.strip())
            if 'passage' in d:
                test.append(d)
    print(f"[Data] 测试集 {len(test)} 条", flush=True)

    # 3. 推理
    print(f"\n=== 任务一 v2.0: BERT+CRF 推理 ===", flush=True)
    for i, s in enumerate(test):
        pid = s['id']
        cf = f"{OUT_DIR}/{pid}.json"
        if os.path.exists(cf):
            continue
        try:
            entities = predict(model, tokenizer, s['passage'])
            with open(cf, 'w', encoding='utf-8') as f:
                json.dump({'entities': entities, 'relations': []}, f, ensure_ascii=False)
        except Exception as e:
            print(f"  [err] {pid}: {e}", flush=True)
            with open(cf, 'w', encoding='utf-8') as f:
                json.dump({'entities': [], 'relations': []}, f, ensure_ascii=False)
        if (i+1) % 20 == 0 or i < 5:
            print(f"  [{i+1}/{len(test)}] {pid}: {len(entities)} entities", flush=True)

    print(f"\n[Done] 推理完成, 缓存: {OUT_DIR}", flush=True)


if __name__ == '__main__':
    main()

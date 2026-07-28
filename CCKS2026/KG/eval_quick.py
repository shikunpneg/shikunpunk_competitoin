"""快速 A榜 评估 - 复用 cache_a_v_a1 预测
- 用 train 80% 当训练(空跑模型), 20% 当验证(用 cache 评估)
- 注意: cache 是 test_a 的预测, 不是 train 的预测, 所以不能用!
- 改: 直接对 train 做 5-fold 5s 快速 F1 (只评估 entities, 不重跑 LLM)
"""
import os, sys, json
from collections import Counter
from sklearn.model_selection import KFold

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE = r"E:\ccks\KG"
DATA_DIR = f"{BASE}/dataset"
TRAIN = f"{DATA_DIR}/train.jsonl"

# 加载 train
train = []
with open(TRAIN, encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        if d: train.append(d)

# 任务一 统计
p_data = [d for d in train if 'passage' in d]
t_data = [d for d in train if 'target_attrs' in d]

print(f"Train: total={len(train)}, p_={len(p_data)}, t_={len(t_data)}")

# 任务一 entities 数统计
ent_lens = [len(d.get('entities', [])) for d in p_data]
rel_lens = [len(d.get('relations', [])) for d in p_data]
print(f"\n=== 任务一 stats ===")
print(f"  实体数: avg={sum(ent_lens)/len(ent_lens):.1f}, max={max(ent_lens)}, min={min(ent_lens)}")
print(f"  关系数: avg={sum(rel_lens)/len(rel_lens):.1f}, max={max(rel_lens)}, min={min(rel_lens)}")
print(f"  实体分布: <5={sum(1 for x in ent_lens if x<5)}, 5-15={sum(1 for x in ent_lens if 5<=x<15)}, 15-30={sum(1 for x in ent_lens if 15<=x<30)}, 30+={sum(1 for x in ent_lens if x>=30)}")

# 任务二 type 分布
type_counter = Counter(d.get('type', '?') for d in t_data)
print(f"\n=== 任务二 stats ===")
print(f"  type 分布: {dict(type_counter)}")

# 计算 baseline F1 (训练集众数策略)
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

# 任务二 5-fold
print(f"\n=== 任务二 5-fold 评估 (训练集众数) ===")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
t2_f1s = []
for fold, (train_idx, val_idx) in enumerate(kf.split(t_data)):
    train_t = [t_data[i] for i in train_idx]
    val_t = [t_data[i] for i in val_idx]
    type_default = {}
    for d in train_t:
        et = d.get('type', 'unknown')
        if et not in type_default:
            type_default[et] = d.get('target_attrs', {})
    tp, fp, fn = 0, 0, 0
    for d in val_t:
        et = d.get('type', 'unknown')
        pred = type_default.get(et, list(type_default.values())[0] if type_default else {})
        pred_set = flat(pred)
        gold_set = flat(d.get('target_attrs', {}))
        tp += len(pred_set & gold_set)
        fp += len(pred_set - gold_set)
        fn += len(gold_set - pred_set)
    p = tp/(tp+fp+1e-9); r = tp/(tp+fn+1e-9)
    f1 = 2*p*r/(p+r+1e-9)
    t2_f1s.append(f1)
    print(f"  Fold{fold+1}: F1={f1:.3f} (P={p:.3f} R={r:.3f})")
avg_t2 = sum(t2_f1s)/5
print(f"  平均: {avg_t2:.3f}")

# 任务二 用 deep copy 一个样本的 target_attrs 看效果
print(f"\n=== 任务二 用 每个type 训练集第一个样本 ===")
for et in ['artifacts', 'architectural_spot', 'landscape']:
    sample_ta = next((d['target_attrs'] for d in t_data if d.get('type')==et), None)
    if sample_ta:
        print(f"  {et}: keys = {list(sample_ta.keys())}")
        for k, v in sample_ta.items():
            if isinstance(v, list):
                print(f"    {k}: {len(v)} items, sample: {v[0] if v else None}")
            elif isinstance(v, dict):
                print(f"    {k}: {v}")
            else:
                print(f"    {k}: {v}")

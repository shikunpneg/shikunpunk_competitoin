"""本地 F1 评估器 - 用 A榜 train 答案评估模型
输入: submit_v_a.csv
评估: 任务一 (entities + relations F1), 任务二 (target_attrs F1)
"""
import os, sys, json, csv
from collections import Counter

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE = r"E:\ccks\KG"
DATA_DIR = f"{BASE}/dataset"
SUBMIT = f"{DATA_DIR}/submit_v_a.csv"  # 改为测试你想评估的文件
TRAIN = f"{DATA_DIR}/train.jsonl"

# 加载 ground truth
truth = {}
with open(TRAIN, encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        truth[d['id']] = d
print(f"[Truth] {len(truth)} 条", flush=True)

# 加载提交
sub = {}
with open(SUBMIT, encoding='utf-8') as f:
    reader = csv.reader(f)
    next(reader)  # header
    for r in reader:
        if not r: continue
        sub[r[0]] = {
            'entities': json.loads(r[1]) if r[1] else [],
            'relations': json.loads(r[2]) if r[2] else [],
            'target_attrs': json.loads(r[3]) if r[3] else {},
        }
print(f"[Submit] {len(sub)} 条", flush=True)

# 评估任务一: entities F1 (token-level micro)
def f1_micro(pred_set, gold_set):
    if not pred_set and not gold_set:
        return 1.0
    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    p = tp / (tp + fp + 1e-9)
    r = tp / (tp + fn + 1e-9)
    return 2 * p * r / (p + r + 1e-9), p, r

def relations_to_set(rels):
    """relations 转 set of tuple (subject, object)"""
    return set((r.get('subject',''), r.get('object','')) for r in rels if r.get('subject') and r.get('object'))

# 任务一评估
print("\n" + "="*50)
print("任务一评估 (passage 任务)")
print("="*50)

p_ids = [tid for tid in truth if tid.startswith('p_')]
e_p, e_r, e_f1 = [], [], []
r_p, r_r, r_f1 = [], [], []
totals = {'tp_e':0,'fp_e':0,'fn_e':0,'tp_r':0,'fp_r':0,'fn_r':0}

for pid in p_ids:
    gold_e = set(truth[pid].get('entities', []))
    gold_r = relations_to_set(truth[pid].get('relations', []))
    pred_e = set(sub.get(pid, {}).get('entities', []))
    pred_r = relations_to_set(sub.get(pid, {}).get('relations', []))

    # entities
    tp = len(pred_e & gold_e); fp = len(pred_e - gold_e); fn = len(gold_e - pred_e)
    totals['tp_e'] += tp; totals['fp_e'] += fp; totals['fn_e'] += fn
    if tp+fp > 0:
        p = tp/(tp+fp); e_p.append(p)
    if tp+fn > 0:
        r = tp/(tp+fn); e_r.append(r)
    if (tp+fp) > 0 and (tp+fn) > 0:
        p, r = tp/(tp+fp), tp/(tp+fn)
        e_f1.append(2*p*r/(p+r) if (p+r)>0 else 0)
    # relations
    tp = len(pred_r & gold_r); fp = len(pred_r - gold_r); fn = len(gold_r - pred_r)
    totals['tp_r'] += tp; totals['fp_r'] += fp; totals['fn_r'] += fn
    if tp+fp > 0:
        p = tp/(tp+fp); r_p.append(p)
    if tp+fn > 0:
        r = tp/(tp+fn); r_r.append(r)
    if (tp+fp) > 0 and (tp+fn) > 0:
        p, r = tp/(tp+fp), tp/(tp+fn)
        r_f1.append(2*p*r/(p+r) if (p+r)>0 else 0)

# micro F1
emp = totals['tp_e']/(totals['tp_e']+totals['fp_e']+1e-9)
emr = totals['tp_e']/(totals['tp_e']+totals['fn_e']+1e-9)
emf = 2*emp*emr/(emp+emr+1e-9)

rmp = totals['tp_r']/(totals['tp_r']+totals['fp_r']+1e-9)
rmr = totals['tp_r']/(totals['tp_r']+totals['fn_r']+1e-9)
rmf = 2*rmp*rmr/(rmp+rmr+1e-9)

print(f"  实体 (entity):")
print(f"    TP={totals['tp_e']}, FP={totals['fp_e']}, FN={totals['fn_e']}")
print(f"    Micro P={emp:.3f} R={emr:.3f} F1={emf:.3f}")
print(f"  关系 (relation):")
print(f"    TP={totals['tp_r']}, FP={totals['fp_r']}, FN={totals['fn_r']}")
print(f"    Micro P={rmp:.3f} R={rmr:.3f} F1={rmf:.3f}")
print(f"  Macro F1 (entity): {sum(e_f1)/max(1,len(e_f1)):.3f}")
print(f"  Macro F1 (relation): {sum(r_f1)/max(1,len(r_f1)):.3f}")


# 任务二评估: target_attrs F1
print("\n" + "="*50)
print("任务二评估 (image 任务)")
print("="*50)

t_ids = [tid for tid in truth if tid.startswith('t')]
def attrs_to_flat_dict(attrs):
    """target_attrs 嵌套dict转扁平"""
    flat = {}
    if not isinstance(attrs, dict): return flat
    for k, v in attrs.items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                flat[f"{k}.{k2}"] = v2
        elif isinstance(v, list):
            for i, item in enumerate(v):
                if isinstance(item, dict):
                    for k2, v2 in item.items():
                        flat[f"{k}[{i}].{k2}"] = v2
                else:
                    flat[f"{k}[{i}]"] = item
        else:
            flat[k] = v
    return flat

t_tp, t_fp, t_fn = 0, 0, 0
for tid in t_ids:
    gold = attrs_to_flat_dict(truth[tid].get('target_attrs', {}))
    pred = attrs_to_flat_dict(sub.get(tid, {}).get('target_attrs', {}))
    gset = set(str(v) for k,v in gold.items() if v)
    pset = set(str(v) for k,v in pred.items() if v)
    t_tp += len(pset & gset)
    t_fp += len(pset - gset)
    t_fn += len(gset - pset)

tmp = t_tp/(t_tp+t_fp+1e-9)
tmr = t_tp/(t_tp+t_fn+1e-9)
tmf = 2*tmp*tmr/(tmp+tmr+1e-9)
print(f"  target_attrs value-level:")
print(f"    TP={t_tp}, FP={t_fp}, FN={t_fn}")
print(f"    Micro P={tmp:.3f} R={tmr:.3f} F1={tmf:.3f}")

# 综合
print("\n" + "="*50)
print("综合")
print("="*50)
# 假设 任务一 60% 任务二 40%
combined = 0.6 * emf + 0.4 * tmf
print(f"  任务一 F1: {emf:.3f} (权重 60%)")
print(f"  任务二 F1: {tmf:.3f} (权重 40%)")
print(f"  加权 F1: {combined:.3f}")
print(f"  同时含 relations: {rmf:.3f} (任务一内部)")

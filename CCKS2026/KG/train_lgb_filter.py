"""
LightGBM 预过滤实体对——特征工程 + 训练 + 评估
"""
import json, re, statistics
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import precision_recall_fscore_support
import warnings
warnings.filterwarnings('ignore')

# Override via env var or default to server path
import os
TRAIN = os.environ.get("TRAIN_PATH", "/root/autodl-tmp/ccks/dataset/train.jsonl")

def load():
    """只加载 passage 数据（任务一）"""
    data = []
    with open(TRAIN, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d and "passage" in d and "entities" in d and "relations" in d:
                data.append(d)
    print(f"加载 {len(data)} 条 passage 数据")
    return data

def find_mentions(text, entity):
    """找到实体在文本中的所有出现位置"""
    positions = []
    start = 0
    while True:
        idx = text.find(entity, start)
        if idx == -1:
            break
        positions.append(idx)
        start = idx + 1
    return positions

def extract_pair_features(e1, e2, text):
    """提取实体对 (e1, e2) 的一维特征向量，确保不抛出异常"""
    feat = []
    
    # 1. 字符距离（最近一次出现的距离）
    p1s = find_mentions(text, e1)
    p2s = find_mentions(text, e2)
    if p1s and p2s:
        min_dist = min(abs(p - q) for p in p1s for q in p2s)
    else:
        min_dist = 9999
    feat.append(min(min_dist, 9999))
    
    # 2. 是否在同一句（简单句号切割）
    sentences = re.split(r'[。！？!?]', text)
    same_sent = 0
    for sent in sentences:
        if e1 in sent and e2 in sent:
            same_sent = 1
            break
    feat.append(same_sent)
    
    # 3. 实体1长度
    feat.append(len(e1))
    
    # 4. 实体2长度
    feat.append(len(e2))
    
    # 5. 重叠字符数
    overlap = len(set(e1) & set(e2))
    feat.append(overlap)
    
    # 6-7. 首次出现位置（归一化 0~1）
    first1 = p1s[0] / max(len(text), 1) if p1s else -1
    first2 = p2s[0] / max(len(text), 1) if p2s else -1
    feat.append(first1)
    feat.append(first2)
    
    # 8. 共现次数
    co_occur = 0
    for sent in sentences:
        if e1 in sent and e2 in sent:
            co_occur += 1
    feat.append(co_occur)
    
    # 9. 首次出现位置差
    if first1 >= 0 and first2 >= 0:
        feat.append(abs(first1 - first2))
    else:
        feat.append(1.0)
    
    # 10. e1 是否是 e2 的子串
    feat.append(1 if e1 in e2 else 0)
    
    # 11. e2 是否是 e1 的子串
    feat.append(1 if e2 in e1 else 0)
    
    # 12. 两实体的编辑距离近似（长度差）
    feat.append(abs(len(e1) - len(e2)))
    
    # 13. 是否含数字/年份
    feat.append(1 if re.search(r'\d', e1) else 0)
    feat.append(1 if re.search(r'\d', e2) else 0)
    
    # 14. 是否含《》（书名号，表示作品名）
    feat.append(1 if '《' in e1 else 0)
    feat.append(1 if '《' in e2 else 0)
    
    # 15. e1 在文本中出现的次数
    feat.append(len(p1s))
    
    # 16. e2 在文本中出现的次数
    feat.append(len(p2s))
    
    return feat

FEATURE_NAMES = [
    'min_dist', 'same_sentence', 'len_e1', 'len_e2', 'overlap_chars',
    'first_pos_e1', 'first_pos_e2', 'co_occur_sent', 'first_pos_diff',
    'e1_in_e2', 'e2_in_e1', 'len_diff', 'has_digit_e1', 'has_digit_e2',
    'has_book_e1', 'has_book_e2', 'freq_e1', 'freq_e2'
]

def build_dataset(data):
    """构建特征矩阵 X 和标签 y"""
    X, y = [], []
    pair_stats = {"pos": 0, "neg": 0}
    
    for d in data:
        text = d["passage"]
        entities = d.get("entities", [])
        rels = d.get("relations", [])
        
        # 正例集合：(subject, object)
        pos_set = set()
        for r in rels:
            s, o = r.get("subject",""), r.get("object","")
            if s and o and s != o:
                pos_set.add((s, o))
        
        # 所有可能的实体对
        for i, e1 in enumerate(entities):
            for e2 in entities[i+1:]:
                if e1 == e2:
                    continue
                feat = extract_pair_features(e1, e2, text)
                label = 1 if (e1, e2) in pos_set or (e2, e1) in pos_set else 0
                X.append(feat)
                y.append(label)
                pair_stats["pos" if label else "neg"] += 1
    
    print(f"总样本: {len(y)}  (正例: {pair_stats['pos']}, 负例: {pair_stats['neg']}, "
          f"比例 1:{pair_stats['neg']/max(pair_stats['pos'],1):.1f})")
    return np.array(X), np.array(y)


def train_eval(X, y):
    """5-fold 交叉验证训练并评估"""
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = {"p": [], "r": [], "f1": []}
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        
        model = lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            class_weight="balanced",
            verbosity=-1,
            random_state=42,
        )
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_val)
        
        p, r, f1, _ = precision_recall_fscore_support(y_val, y_pred, average="binary")
        scores["p"].append(p)
        scores["r"].append(r)
        scores["f1"].append(f1)
        
        print(f"  Fold{fold+1}: P={p:.3f} R={r:.3f} F1={f1:.3f}")
    
    print(f"\n  5-fold avg: P={np.mean(scores['p']):.3f} R={np.mean(scores['r']):.3f} F1={np.mean(scores['f1']):.3f}")
    return model


def analyze_thresholds(X, y, model):
    """分析不同阈值下的效果"""
    from sklearn.metrics import precision_recall_curve
    
    y_prob = model.predict_proba(X)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y, y_prob)
    
    print(f"\n阈值分析:")
    print(f"  {'阈值':<8} {'Precision':<10} {'Recall':<10} {'F1':<10}")
    best_f1, best_t = 0, 0.5
    for i, t in enumerate(thresholds):
        p, r = precisions[i], recalls[i]
        f1 = 2 * p * r / (p + r + 1e-9)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    
    # 打印几个关键点
    for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        idx = np.searchsorted(thresholds, t, side="right")
        p, r = precisions[idx], recalls[idx]
        f1 = 2 * p * r / (p + r + 1e-9) if (p + r) > 0 else 0
        star = " <-- best" if abs(t - best_t) < 0.02 else ""
        print(f"  {t:<8.2f} {p:<10.3f} {r:<10.3f} {f1:<10.3f}{star}")
    
    print(f"\n  最佳阈值: {best_t:.2f} (F1={best_f1:.3f})")
    return best_t


def feature_importance(model):
    """打印特征重要性"""
    imp = model.feature_importances_
    ranked = sorted(zip(FEATURE_NAMES, imp), key=lambda x: -x[1])
    print(f"\n特征重要性 (top 10):")
    for name, score in ranked[:10]:
        bar = "█" * int(score / max(imp) * 20)
        print(f"  {name:<18} {score:5.0f} {bar}")


if __name__ == "__main__":
    print("=" * 50)
    print("LightGBM 实体对预过滤 特征工程 + 训练")
    print("=" * 50)
    
    data = load()
    X, y = build_dataset(data)
    
    print(f"\n特征维度: {X.shape[1]}")
    print(f"特征名称: {FEATURE_NAMES}")
    
    print(f"\n--- 5-fold 交叉验证 ---")
    model = train_eval(X, y)
    
    best_t = analyze_thresholds(X, y, model)
    
    feature_importance(model)
    
    # 保存模型
    import pickle
    model_path = os.environ.get("MODEL_PATH", "/root/autodl-tmp/ccks/lgb_filter.pkl")
    with open(model_path, "wb") as f:
        pickle.dump({"model": model, "threshold": best_t, "feature_names": FEATURE_NAMES}, f)
    print(f"\n模型已保存: {model_path}")

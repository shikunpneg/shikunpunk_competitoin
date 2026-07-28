"""LightGBM 实体对预过滤工具
用法:
  from lgb_filter import LGBFilter
  
  flt = LGBFilter("E:/ccks/KG/lgb_filter.pkl")
  pairs = flt.filter_pairs(entities, text, threshold=0.6)
  # pairs = [(e1, e2, prob), ...]
"""
import json, re, pickle, os
import numpy as np

FEATURE_NAMES = [
    'min_dist', 'same_sentence', 'len_e1', 'len_e2', 'overlap_chars',
    'first_pos_e1', 'first_pos_e2', 'co_occur_sent', 'first_pos_diff',
    'e1_in_e2', 'e2_in_e1', 'len_diff', 'has_digit_e1', 'has_digit_e2',
    'has_book_e1', 'has_book_e2', 'freq_e1', 'freq_e2'
]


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
    """提取实体对 (e1, e2) 的 18 维特征向量"""
    feat = []

    # 1. 字符距离（最近一次出现的距离）
    p1s = find_mentions(text, e1)
    p2s = find_mentions(text, e2)
    if p1s and p2s:
        min_dist = min(abs(p - q) for p in p1s for q in p2s)
    else:
        min_dist = 9999
    feat.append(min(min_dist, 9999))

    # 2. 是否在同一句（句号/感叹号/问号切割）
    sentences = re.split(r'[。！？!?]', text)
    same_sent = 0
    for sent in sentences:
        if e1 in sent and e2 in sent:
            same_sent = 1
            break
    feat.append(same_sent)

    # 3-4. 实体长度
    feat.append(len(e1))
    feat.append(len(e2))

    # 5. 重叠字符数
    overlap = len(set(e1) & set(e2))
    feat.append(overlap)

    # 6-7. 首次出现位置（归一化 0~1）
    first1 = p1s[0] / max(len(text), 1) if p1s else -1
    first2 = p2s[0] / max(len(text), 1) if p2s else -1
    feat.append(first1)
    feat.append(first2)

    # 8. 共现句子数
    co_occur = sum(1 for sent in sentences if e1 in sent and e2 in sent)
    feat.append(co_occur)

    # 9. 首次出现位置差
    if first1 >= 0 and first2 >= 0:
        feat.append(abs(first1 - first2))
    else:
        feat.append(1.0)

    # 10-11. 子串关系
    feat.append(1 if e1 in e2 else 0)
    feat.append(1 if e2 in e1 else 0)

    # 12. 长度差
    feat.append(abs(len(e1) - len(e2)))

    # 13-14. 是否含数字
    feat.append(1 if re.search(r'\d', e1) else 0)
    feat.append(1 if re.search(r'\d', e2) else 0)

    # 15-16. 是否含《》（书名号）
    feat.append(1 if '《' in e1 else 0)
    feat.append(1 if '《' in e2 else 0)

    # 17-18. 文本中出现频次
    feat.append(len(p1s))
    feat.append(len(p2s))

    return feat


class LGBFilter:
    """LightGBM 实体对预过滤器"""

    def __init__(self, model_path):
        with open(model_path, "rb") as f:
            data = pickle.load(f)
        self.model = data["model"]
        self.threshold = data.get("threshold", 0.6)
        print(f"[LGBFilter] loaded, best_threshold={self.threshold:.2f}", flush=True)

    def score_pairs(self, entities, text):
        """给所有实体对打分, 返回 [(e1, e2, prob), ...] 按概率降序"""
        pairs = []
        n = len(entities)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                e1, e2 = entities[i], entities[j]
                feat = extract_pair_features(e1, e2, text)
                prob = self.model.predict_proba([feat])[0, 1]
                pairs.append((e1, e2, float(prob)))
        # 按概率降序
        pairs.sort(key=lambda x: -x[2])
        return pairs

    def filter_pairs(self, entities, text, threshold=None):
        """过滤实体对, 返回概率高于阈值的 [(e1, e2, prob), ...]"""
        if threshold is None:
            threshold = self.threshold
        all_pairs = self.score_pairs(entities, text)
        filtered = [(e1, e2, p) for e1, e2, p in all_pairs if p >= threshold]
        return filtered

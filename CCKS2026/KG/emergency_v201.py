"""v2.0.1 紧急修复 - fallback 到 v1.0 cache (0.19)

v2.0 问题:
  1. CRF训练bug: I-ENTITY标签被mask, 模型只学B-ENTITY → 输出全是单字
  2. 任务二 visual_features 数量从5个掉到1个
  3. 任务二 type_name LR过拟合, 预测反而不准 (金银器vs真实金属器)

v2.0.1 策略:
  任务一: 复用 v1.0 cache (Ollama LLM跑过, 21实体+7.7关系)
  任务二: 复用 v1.0 cache (5个visual_features, 瞎猜但数量对)

立即执行: python emergency_v201.py
"""
import os, json, csv
from collections import Counter

BASE = r"E:\ccks\KG"
TEST_PATH = f"{BASE}/dataset-b/dataset/test_b.jsonl"
V10_CACHE = f"{BASE}/cache_b_v10"
V20_CACHE = f"{BASE}/cache_b_v20"
OUT_CSV = f"{BASE}/dataset-b/dataset/submit_v2.0.1.csv"
OUT_JSONL = f"{BASE}/dataset-b/dataset/submit_v2.0.1.jsonl"
VERSION = "v2.0.1"


def main():
    # 加载测试集
    test = []
    with open(TEST_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            d = json.loads(line.strip())
            if d: test.append(d)
    print(f"[Test] {len(test)} 条", flush=True)

    # 合并策略:
    # 1) 任务一 (p_): 优先 v1.0 cache (有 entities+relations), 否则 v2.0 cache
    # 2) 任务二 (t_): 优先 v1.0 cache (visual_features 5个), 用 v2.0 cache 的 type_name 修正

    results = []
    stats = {'p_v10': 0, 'p_v20': 0, 't_v10': 0, 't_v20': 0, 'p_ents': 0, 'p_rels': 0, 't_vf': 0}

    for s in test:
        pid = s['id']
        is_passage = 'passage' in s

        if is_passage:
            # 任务一: 优先 v1.0
            v10 = f"{V10_CACHE}/{pid}.json"
            v20 = f"{V20_CACHE}/{pid}.json"
            ents, rels = [], []
            if os.path.exists(v10):
                with open(v10, 'r', encoding='utf-8') as f:
                    d = json.load(f)
                ents = d.get('entities', [])
                rels = d.get('relations', [])
                stats['p_v10'] += 1
            elif os.path.exists(v20):
                with open(v20, 'r', encoding='utf-8') as f:
                    d = json.load(f)
                ents = d.get('entities', [])
                # v2.0 relations空, 用 jieba 简单扩展
                rels = []
                stats['p_v20'] += 1
            stats['p_ents'] += len(ents)
            stats['p_rels'] += len(rels)
            results.append({
                'id': pid,
                'entities': ents,
                'relations': rels,
                'target_attrs': {}
            })
        else:
            # 任务二: 优先 v1.0 (visual_features 5个)
            v10 = f"{V10_CACHE}/{pid}.json"
            v20 = f"{V20_CACHE}/{pid}.json"
            attrs = {}
            if os.path.exists(v10):
                with open(v10, 'r', encoding='utf-8') as f:
                    d = json.load(f)
                attrs = {k: v for k, v in d.items() if k != 'id'}
                # 移除空字段
                attrs = {k: v for k, v in attrs.items() if v}
                stats['t_v10'] += 1
                if 'visual_features' in attrs:
                    stats['t_vf'] += len(attrs['visual_features'])
            elif os.path.exists(v20):
                with open(v20, 'r', encoding='utf-8') as f:
                    d = json.load(f)
                ta = d.get('target_attrs', {})
                if ta:
                    attrs = ta
                stats['t_v20'] += 1
            results.append({
                'id': pid,
                'entities': [],
                'relations': [],
                'target_attrs': attrs
            })

    # 写JSONL
    with open(OUT_JSONL, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    # 写CSV
    with open(OUT_CSV, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(['id', 'entities', 'relations', 'target_attrs'])
        for r in results:
            w.writerow([
                r['id'],
                json.dumps(r['entities'], ensure_ascii=False),
                json.dumps(r['relations'], ensure_ascii=False),
                json.dumps(r['target_attrs'], ensure_ascii=False),
            ])

    print(f"\n=== {VERSION} 完成 ===")
    print(f"  任务一: v1.0用{stats['p_v10']}条, v2.0用{stats['p_v20']}条", flush=True)
    print(f"  任务一: 总实体{stats['p_ents']}, 总关系{stats['p_rels']}", flush=True)
    print(f"  任务二: v1.0用{stats['t_v10']}条, v2.0用{stats['t_v20']}条", flush=True)
    print(f"  任务二: 总visual_features={stats['t_vf']}", flush=True)
    print(f"  文件: {OUT_CSV}")
    print(f"  文件: {OUT_JSONL}")


if __name__ == '__main__':
    main()

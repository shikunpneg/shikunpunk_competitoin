# ================== Cell 4: 全局配置 + Few-shot 准备 ==================
import json, os, re, csv, time, random
from collections import Counter, defaultdict

BASE = "/content/dataset-b/dataset"
TRAIN_PATH = f"{BASE}/train.jsonl"
TEST_PATH = f"{BASE}/test_b.jsonl"
OUTPUT_CSV = f"{BASE}/submit_v2.0.csv"
OUTPUT_JSONL = f"{BASE}/submit_v2.0.jsonl"
CACHE_DIR = "/content/cache_b_v20"
os.makedirs(CACHE_DIR, exist_ok=True)

# 加载测试集
test_samples = []
with open(TEST_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line: continue
        test_samples.append(json.loads(line))

t1_samples = [s for s in test_samples if 'passage' in s]
t2_samples = [s for s in test_samples if 'passage' not in s]
print(f"测试集: {len(test_samples)}条 (任务一{len(t1_samples)} + 任务二{len(t2_samples)})")

# 准备任务一few-shot: 从训练集抽3个真实样本
random.seed(42)
train_samples = []
with open(TRAIN_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line: continue
        train_samples.append(json.loads(line))

t1_train = [s for s in train_samples if 'passage' in s]
T1_FEWSHOT = random.sample(t1_train, min(3, len(t1_train)))
print(f"任务一few-shot: {len(T1_FEWSHOT)}个示例")

# 任务二few-shot: 每个type抽3个
t2_train = [s for s in train_samples if 'passage' not in s]
by_type = defaultdict(list)
for s in t2_train:
    by_type[s['type']].append(s)
T2_FEWSHOT = {t: random.sample(lst, min(3, len(lst))) for t, lst in by_type.items()}
print(f"任务二few-shot: {dict((k, len(v)) for k, v in T2_FEWSHOT.items())}")

# 训练集type统计 (用于任务二fallback)
type_stats = defaultdict(lambda: defaultdict(Counter))
for s in t2_train:
    t = s.get('type', '')
    ta = s.get('target_attrs', {})
    for k, v in ta.items():
        if isinstance(v, dict):
            tn = v.get('type_name', '') or v.get('style_name', '')
            st = v.get('sub_type', '') or v.get('sub_style', '')
            if isinstance(tn, str) and tn: type_stats[t][k+'_name'].update([tn])
            if isinstance(st, str) and st: type_stats[t][k+'_sub'].update([st])
        elif isinstance(v, list):
            for it in v:
                if isinstance(it, dict):
                    ve = it.get('visual_elements', '') or it.get('style_name', '')
                    sf = it.get('specific_feature', '') or it.get('sub_style', '')
                    if isinstance(ve, str) and ve: type_stats[t][k+'_elem'].update([ve])
                    if isinstance(sf, str) and sf: type_stats[t][k+'_feat'].update([sf])

print("✓ 配置完成")

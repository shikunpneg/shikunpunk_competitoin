"""健康检查: cache 完整度 / CSV 格式 / 字段 / 错误
用法:
  python health_check.py            # 单次检查
  python health_check.py --watch    # 监控模式 (60s 一次)
"""
import os, sys, json, time, argparse, csv
from datetime import datetime
from collections import Counter
# Force UTF-8 stdout for Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE = r"E:\ccks\KG"
TEST_PATH = f"{BASE}/dataset-b/dataset/test_b.jsonl"
SUBMIT_DIR = f"{BASE}/dataset-b/dataset"


def check_test_data():
    """检查测试集"""
    issues = []
    if not os.path.exists(TEST_PATH):
        return ['测试集不存在!']
    p_cnt = t_cnt = 0
    with open(TEST_PATH, encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if 'passage' in d: p_cnt += 1
            elif 'media_paths' in d: t_cnt += 1
    print(f"  测试集: p={p_cnt}, t={t_cnt}")
    if p_cnt != 200: issues.append(f"任务一条数异常: {p_cnt} (期望 200)")
    if t_cnt != 202: issues.append(f"任务二条数异常: {t_cnt} (期望 202)")
    return issues


def check_cache(name, path, prefix, expected=200):
    """检查 cache 完整度"""
    if not os.path.exists(path):
        return [f"{name} 不存在"]
    files = [f for f in os.listdir(path) if f.startswith(prefix) and f.endswith('.json')]
    cnt = len(files)
    pct = 100 * cnt / expected
    print(f"  {name}: {cnt}/{expected} ({pct:.0f}%)")
    issues = []
    if cnt < expected * 0.95:
        issues.append(f"{name} 不完整: {cnt}/{expected}")
    return issues


def check_submit_csv(path):
    """检查提交 CSV 格式"""
    if not os.path.exists(path):
        return [f"文件不存在: {path}"]
    issues = []
    with open(path, encoding='utf-8') as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            return ['CSV空文件']
        if header[:4] != ['id', 'entities', 'relations', 'target_attrs']:
            issues.append(f"表头错: {header[:4]}")
        rows = list(reader)
    n = len(rows)
    print(f"  {os.path.basename(path)}: {n} 行")

    # 字段统计
    p_ents, p_rels, t_attrs, bad_json = 0, 0, 0, 0
    t_types = Counter()
    for r in rows:
        if not r: continue
        pid = r[0]
        try:
            ents = json.loads(r[1]) if r[1] else []
            rels = json.loads(r[2]) if r[2] else []
            ta = json.loads(r[3]) if r[3] else {}
        except json.JSONDecodeError:
            bad_json += 1
            continue
        if pid.startswith('p_'):
            p_ents += len(ents) if isinstance(ents, list) else 0
            p_rels += len(rels) if isinstance(rels, list) else 0
        elif pid.startswith('t'):
            t_attrs += 1
            if isinstance(ta, dict):
                for k in ['artifacts_type', 'architectural_type', 'landscape_type']:
                    if k in ta:
                        t_types[k] += 1
    if p_ents: print(f"    任务一: 实体 {p_ents} ({p_ents/max(1,sum(1 for r in rows if r and r[0].startswith('p_'))):.1f}/条), 关系 {p_rels}")
    if t_attrs: print(f"    任务二: 有效target_attrs {t_attrs}, type分布 {dict(t_types)}")
    if bad_json: issues.append(f"JSON解析失败: {bad_json} 行")
    return issues


def find_latest_submit():
    """找最新提交文件"""
    files = []
    for f in os.listdir(SUBMIT_DIR):
        if f.startswith('submit_v') and f.endswith('.csv'):
            full = f"{SUBMIT_DIR}/{f}"
            files.append((os.path.getmtime(full), full))
    if not files: return None
    files.sort()
    return files[-1][1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()

    def run_once():
        print(f"\n{'='*60}")
        print(f"  健康检查 @ {datetime.now().strftime('%H:%M:%S')}")
        print(f"{'='*60}")
        all_issues = []

        # 1. 测试集
        print("\n[1] 测试集")
        all_issues += check_test_data()

        # 2. cache 完整度
        print("\n[2] Cache 完整度")
        all_issues += check_cache("cache_b_v10 (LLM基线)", f"{BASE}/cache_b_v10", 'p_', 200)
        all_issues += check_cache("cache_b_v22 (LLM v2.2)", f"{BASE}/cache_b_v22", 'p_', 200)
        all_issues += check_cache("cache_b_v30 (BERT)", f"{BASE}/cache_b_v30", 'p_', 200)
        # 任务二 cache (t1_ t2_ t3_)
        for c in ['cache_b_v10', 'cache_b_v22', 'cache_b_v30']:
            path = f"{BASE}/{c}"
            if os.path.exists(path):
                t1 = sum(1 for f in os.listdir(path) if f.startswith('t1_') and f.endswith('.json'))
                t2 = sum(1 for f in os.listdir(path) if f.startswith('t2_') and f.endswith('.json'))
                t3 = sum(1 for f in os.listdir(path) if f.startswith('t3_') and f.endswith('.json'))
                print(f"  {c} t_: t1={t1}, t2={t2}, t3={t3}")

        # 3. 最新提交
        print("\n[3] 最新提交")
        latest = find_latest_submit()
        if latest:
            print(f"  最新: {os.path.basename(latest)}")
            all_issues += check_submit_csv(latest)
        else:
            all_issues.append("未找到提交文件")

        # 4. 总结
        print(f"\n{'='*60}")
        if all_issues:
            print(f"  ⚠️  发现 {len(all_issues)} 个问题:")
            for i in all_issues:
                print(f"    - {i}")
        else:
            print(f"  ✅ 健康")
        print(f"{'='*60}\n")
        return len(all_issues) == 0

    if args.watch:
        while True:
            run_once()
            time.sleep(60)
    else:
        sys.exit(0 if run_once() else 1)


if __name__ == '__main__':
    main()

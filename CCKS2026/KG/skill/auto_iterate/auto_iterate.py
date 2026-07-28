"""CCKS B榜 自动迭代主调度
用法:
  python auto_iterate.py                    # 自动监控+启动下一版本
  python auto_iterate.py --score 0.25       # 提交分数后自动选下一版本
  python auto_iterate.py --version v4.0     # 强制跑指定版本
"""
import os, sys, json, time, subprocess, argparse
from datetime import datetime

BASE = r"E:\ccks\KG"
SKILL_DIR = f"{BASE}/skill/auto_iterate"
STATE_FILE = f"{SKILL_DIR}/state.json"
LOG_DIR = f"{SKILL_DIR}/logs"
os.makedirs(LOG_DIR, exist_ok=True)

# 版本策略: (下一版本, 最低分, 最高分, 描述, 子脚本)
VERSION_PLAN = [
    # (version, score_threshold, 描述, sub_script)
    ("v1.0", -1, 0.20, "基线 Ollama qwen2.5:7b", "v1_baseline"),
    ("v3.0", 0.19, 0.22, "BERT+CRF 合并 (本次试错)", "v3_bert"),
    ("v4.0", 0.22, 0.27, "relations 强prompt (20+条)", "v4_relations"),
    ("v5.0", 0.27, 0.32, "jieba + BERT + LLM 融合", "v5_ensemble"),
    ("v6.0", 0.32, 0.37, "Qwen-14B/32B 全量", "v6_bigllm"),
    ("v7.0", 0.37, 0.42, "LoRA微调 + Qwen-VL 看图", "v7_lora_vl"),
    ("v8.0", 0.42, 0.46, "5-fold 验证 + rule 后处理", "v8_validate"),
    ("v9.0", 0.46, 0.49, "集成多版本", "v9_stack"),
    ("v10.0", 0.49, 0.55, "全量二次微调", "v10_finetune"),
]


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {
        'current_score': 0.0,
        'best_score': 0.0,
        'best_version': None,
        'history': [],
        'next_version': 'v4.0',
        'last_check': None,
    }


def save_state(state):
    state['last_check'] = datetime.now().isoformat()
    with open(STATE_FILE, 'w', encoding='utf-8') as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def select_next_version(score):
    """根据分数选下一版本"""
    for v, lo, hi, desc, sub in VERSION_PLAN:
        if lo <= score < hi:
            return v, desc, sub
    return "v10.0", "全量二次微调", "v10_finetune"


def log(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    log_file = f"{LOG_DIR}/iter_{datetime.now().strftime('%Y%m%d')}.log"
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def run_health_check():
    """运行健康检查"""
    log("=== 健康检查 ===")
    cmd = [sys.executable, f"{SKILL_DIR}/health_check.py"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout)
    if r.returncode != 0:
        log(f"健康检查失败: {r.stderr[:200]}")
    return r.returncode == 0


def run_version(version):
    """启动指定版本子脚本"""
    sub = f"versions/{version.replace('.', '_').replace('v', 'v')}.py"
    sub_path = f"{SKILL_DIR}/{sub}"
    if not os.path.exists(sub_path):
        log(f"子脚本不存在: {sub_path}")
        # 兜底：直接用通用 run_v1
        sub_path = f"{BASE}/run_v1.0_t1.py"
    log(f"=== 启动 {version} ===")
    log(f"  脚本: {sub_path}")
    log_file = f"{LOG_DIR}/{version}_{datetime.now().strftime('%H%M%S')}.log"
    r = subprocess.run([sys.executable, sub_path], capture_output=True, text=True)
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write(f"=== {version} @ {datetime.now()} ===\n")
        f.write("STDOUT:\n" + r.stdout + "\n")
        f.write("STDERR:\n" + r.stderr + "\n")
    log(f"  完成, exit={r.returncode}, 日志: {log_file}")
    return r.returncode == 0


def submit_score(score, version):
    """提交分数到 state.json"""
    state = load_state()
    state['current_score'] = score
    state['history'].append({
        'version': version,
        'score': score,
        'time': datetime.now().isoformat()
    })
    if score > state['best_score']:
        state['best_score'] = score
        state['best_version'] = version
        log(f"  ★ 新最佳: {version} = {score}")
    # 选下一版本
    next_v, desc, sub = select_next_version(score)
    state['next_version'] = next_v
    save_state(state)
    log(f"分数: {score} -> 下一版本: {next_v} ({desc})")
    return next_v


def watch_loop():
    """监控循环: 定时健康检查"""
    log("=== 启动自动监控 (每 60s 检查一次) ===")
    while True:
        run_health_check()
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--score', type=float, help='提交当前分数')
    parser.add_argument('--version', type=str, help='强制跑指定版本')
    parser.add_argument('--watch', action='store_true', help='监控模式')
    parser.add_argument('--status', action='store_true', help='看状态')
    args = parser.parse_args()

    state = load_state()

    if args.status:
        print(json.dumps(state, indent=2, ensure_ascii=False))
        return

    if args.watch:
        watch_loop()
        return

    if args.score is not None:
        # 提交分数
        cur_v = state.get('next_version', 'v4.0')
        next_v = submit_score(args.score, cur_v)
        log(f"=== 自动启动下一版本 {next_v} ===")
        if run_version(next_v):
            log(f"  {next_v} 完成, 等你提交分数后继续")
        return

    if args.version:
        run_version(args.version)
        return

    # 默认: 健康检查 + 提示下一步
    run_health_check()
    next_v = state.get('next_version', 'v4.0')
    print(f"\n当前最佳: {state.get('best_score', 0):.4f} ({state.get('best_version', '?')})")
    print(f"下一版本: {next_v}")
    print(f"\n使用方式:")
    print(f"  python auto_iterate.py --score 0.25    # 提交分数自动迭代")
    print(f"  python auto_iterate.py --version v4.0  # 手动跑指定版本")
    print(f"  python auto_iterate.py --watch         # 监控模式")


if __name__ == '__main__':
    main()

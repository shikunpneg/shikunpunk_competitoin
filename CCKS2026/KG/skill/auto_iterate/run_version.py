"""单版本启动器
用法:
  python run_version.py v4.0    # 启动 v4.0
"""
import os, sys, json, subprocess
from datetime import datetime

BASE = r"E:\ccks\KG"
SKILL_DIR = f"{BASE}/skill/auto_iterate"
LOG_DIR = f"{SKILL_DIR}/logs"
os.makedirs(LOG_DIR, exist_ok=True)

VERSION_MAP = {
    'v1.0': f"{BASE}/run_v1.0_t1.py",  # 基线
    'v3.0': f"{BASE}/merge_v30.py",    # BERT合并
    'v4.0': f"{BASE}/run_v4_relations.py",  # relations 强prompt
    'v5.0': f"{BASE}/run_v5_ensemble.py",   # jieba+BERT+LLM融合
    'v6.0': f"{BASE}/run_v6_bigllm.py",     # 14B/32B
    'v7.0': f"{BASE}/run_v7_lora_vl.py",    # LoRA + VL
    'v8.0': f"{BASE}/run_v8_validate.py",   # 验证集
    'v9.0': f"{BASE}/run_v9_stack.py",      # 集成
    'v10.0': f"{BASE}/run_v10_finetune.py", # 全量微调
}


def main():
    if len(sys.argv) < 2:
        print("用法: python run_version.py v4.0")
        print(f"可用版本: {list(VERSION_MAP.keys())}")
        return
    v = sys.argv[1]
    if v not in VERSION_MAP:
        print(f"未知版本: {v}")
        print(f"可用版本: {list(VERSION_MAP.keys())}")
        return
    script = VERSION_MAP[v]
    if not os.path.exists(script):
        print(f"脚本不存在: {script}")
        return

    log_file = f"{LOG_DIR}/{v}_{datetime.now().strftime('%H%M%S')}.log"
    print(f"[{datetime.now():%H:%M:%S}] 启动 {v}: {script}")
    print(f"  日志: {log_file}")
    r = subprocess.run([sys.executable, script], capture_output=True, text=True)
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write(f"=== {v} @ {datetime.now()} ===\n")
        f.write("STDOUT:\n" + r.stdout + "\n")
        f.write("STDERR:\n" + r.stderr + "\n")
    print(f"  完成 exit={r.returncode}")
    print(f"  日志: {log_file}")


if __name__ == '__main__':
    main()

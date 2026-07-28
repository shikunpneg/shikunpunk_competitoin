"""B榜 v2.0 一键运行 - 训练+推理+提交

流程:
  1. 训练 BERT+CRF (任务一)
  2. 训练 CLIP+LR (任务二)
  3. 推理任务一
  4. 推理任务二
  5. 合并生成 submit_v2.0.csv/jsonl

用法: python run_v2.0.py
"""
import os, sys, time
import subprocess

BASE = r"E:\ccks\KG"

def run_step(name, script, cwd=None):
    print(f"\n{'='*60}", flush=True)
    print(f"  {name}", flush=True)
    print(f"{'='*60}", flush=True)
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, script],
        cwd=cwd or BASE,
        capture_output=False
    )
    elapsed = time.time() - t0
    print(f"\n  [{name}] 用时{elapsed/60:.1f}min, 退出码={result.returncode}", flush=True)
    return result.returncode == 0


def main():
    print(f"\n=== B榜 v2.0 完整流程 ===", flush=True)
    print(f"  任务一: BERT+CRF (60%权重)", flush=True)
    print(f"  任务二: CLIP+LR (40%权重)", flush=True)
    print(f"  底座: bert-base-chinese + ViT-B/32", flush=True)

    steps = [
        ("[1/5] 训练任务一 BERT+CRF", f"{BASE}/skill/bert_crf_ner/train_bert_crf.py"),
        ("[2/5] 训练任务二 CLIP+LR", f"{BASE}/skill/clip_lr_attr/train_clip_lr.py"),
        ("[3/5] 推理任务一", f"{BASE}/skill/bert_crf_ner/infer_bert_crf.py"),
        ("[4/5] 推理任务二", f"{BASE}/skill/clip_lr_attr/infer_clip_lr.py"),
        ("[5/5] 合并生成 v2.0 提交", f"{BASE}/merge_submit_v20.py"),
    ]

    for name, script in steps:
        ok = run_step(name, script)
        if not ok:
            print(f"\n[FAIL] {name} 失败, 终止", flush=True)
            return

    print(f"\n{'='*60}", flush=True)
    print(f"  v2.0 全部完成!", flush=True)
    print(f"  提交: {BASE}/dataset-b/dataset/submit_v2.0.csv", flush=True)
    print(f"  提交: {BASE}/dataset-b/dataset/submit_v2.0.jsonl", flush=True)
    print(f"{'='*60}", flush=True)


if __name__ == '__main__':
    main()

"""Colab 升级方案 v2.0 - 最大化LLM参数
================================================
目标: 跑Qwen2.5-14B (任务一) + Qwen2.5-VL-7B (任务二)
硬件要求: Colab Pro A100 40GB (免费版T4 16GB只能跑7B)
预计耗时: 402条 × 2-3秒/条 ≈ 20-30分钟
================================================
"""

# ================== Cell 1: 安装依赖 ==================
!pip install -q transformers accelerate bitsandbytes
!pip install -q qwen-vl-utils
!pip install -q modelscope  # 国内镜像下载加速

import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"显存: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")

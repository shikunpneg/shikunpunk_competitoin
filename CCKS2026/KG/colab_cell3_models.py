# ================== Cell 3: 下载模型（用国内镜像加速） ==================
import os

# 设置HuggingFace国内镜像 (国内Colab友好)
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HUGGINGFACE_HUB_CACHE'] = '/content/hf_cache'
os.environ['TRANSFORMERS_CACHE'] = '/content/hf_cache'

# 也可以用ModelScope镜像下载
# !pip install -q modelscope
# from modelscope import snapshot_download
# model_dir = snapshot_download('qwen/Qwen2.5-14B-Instruct', cache_dir='/content/models')

# 方法: 直接用transformers下载
from huggingface_hub import snapshot_download

print("开始下载 Qwen2.5-14B-Instruct (任务一)...")
MODEL_T1 = snapshot_download(
    repo_id="Qwen/Qwen2.5-14B-Instruct",
    cache_dir="/content/models",
    allow_patterns=["*.json", "*.txt", "*.safetensors", "tokenizer*"],
)
print(f"✓ 任务一模型: {MODEL_T1}")

print("\n开始下载 Qwen2.5-VL-7B-Instruct (任务二)...")
MODEL_T2 = snapshot_download(
    repo_id="Qwen/Qwen2.5-VL-7B-Instruct",
    cache_dir="/content/models",
    allow_patterns=["*.json", "*.txt", "*.safetensors", "tokenizer*", "preprocessor*", "merges*", "vocab*"],
)
print(f"✓ 任务二模型: {MODEL_T2}")

!du -sh /content/models/* 2>/dev/null | head

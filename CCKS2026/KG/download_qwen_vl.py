"""快速下载Qwen2.5-VL-3B-Instruct到本地 (走国内镜像)
模型: Qwen/Qwen2.5-VL-3B-Instruct
"""
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from huggingface_hub import snapshot_download

model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
local_dir = "D:/models/Qwen2.5-VL-3B-Instruct"

print(f'开始下载 {model_id} 到 {local_dir}')
print('使用 hf-mirror.com 镜像 (国内加速)')

try:
    path = snapshot_download(
        repo_id=model_id,
        local_dir=local_dir,
        max_workers=4,
        ignore_patterns=["*.bin", "*.gguf"],  # 跳过二进制GGUF，只下safetensors
    )
    print(f'\n下载完成! 路径: {path}')
    print('下一步运行: python test_v5.py')
except Exception as e:
    print(f'下载失败: {e}')
    print('尝试另一个镜像: https://hf-mirror.com 或 modelScope')

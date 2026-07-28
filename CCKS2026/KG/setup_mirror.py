"""用HuggingFace国内镜像快速下载并加载 Qwen2.5-VL
环境变量 HF_ENDPOINT 设为 https://hf-mirror.com 即可走国内镜像
"""
import os
# 设置国内镜像 (重要!)
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '0'  # 避免transfer报错
print('HF_ENDPOINT =', os.environ.get('HF_ENDPOINT'))
print('准备下载 Qwen2.5-VL-3B-Instruct (比7B小，更快)')
print('预计大小: ~6-7GB, 速度: 5-10MB/s, 时间: 10-20分钟')

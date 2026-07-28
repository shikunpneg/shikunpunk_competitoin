"""ModelScope国内镜像下载Qwen2.5-VL-3B-Instruct
ModelScope默认从 modelscope.cn 下载，国内极快
"""
from modelscope import snapshot_download
import os

# 改用 2B-Instruct 体积更小,下载更快,避免空间不足
model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
local_dir = "E:/models/Qwen2.5-VL-3B-Instruct"

os.makedirs(os.path.dirname(local_dir), exist_ok=True)

print(f'开始下载 {model_id} 到 {local_dir}')
print('使用 ModelScope 国内镜像 (阿里达摩院)')

try:
    path = snapshot_download(
        model_id=model_id,
        local_dir=local_dir,
        max_workers=4,
    )
    print(f'\n下载完成! 路径: {path}')
except Exception as e:
    print(f'下载失败: {e}')
    import traceback
    traceback.print_exc()

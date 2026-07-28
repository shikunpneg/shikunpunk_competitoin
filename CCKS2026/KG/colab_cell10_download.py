# ================== Cell 10: 下载提交文件 ==================
from google.colab import files
import shutil

# 压缩
shutil.make_archive('/content/submit_v2.0', 'zip', '/content/dataset-b/dataset',
                    base_dir='submit_v2.0.csv')

# 下载
files.download('/content/submit_v2.0.zip')
print("✓ 提交文件已下载: submit_v2.0.zip (含 submit_v2.0.csv + submit_v2.0.jsonl)")

# 同时保存到Drive备份
import os
os.makedirs('/content/drive/MyDrive/KG/submits/', exist_ok=True)
shutil.copy(OUTPUT_CSV, '/content/drive/MyDrive/KG/submits/submit_v2.0.csv')
shutil.copy(OUTPUT_JSONL, '/content/drive/MyDrive/KG/submits/submit_v2.0.jsonl')
print("✓ 已备份到 Google Drive: /MyDrive/KG/submits/")

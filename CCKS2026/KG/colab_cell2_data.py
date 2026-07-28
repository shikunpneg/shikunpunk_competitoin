# ================== Cell 2: 上传数据集 ==================
# 方法1: 直接上传B榜压缩包 (如果有)
# from google.colab import files
# uploaded = files.upload()  # 选择 dataset-b.zip

# 方法2: 从Google Drive挂载
from google.colab import drive
drive.mount('/content/drive')

# 假设你把dataset-b放在Drive的KG文件夹下
import shutil, os
DRIVE_PATH = "/content/drive/MyDrive/KG/dataset-b.zip"
LOCAL_PATH = "/content/dataset-b.zip"

if os.path.exists(DRIVE_PATH):
    shutil.copy(DRIVE_PATH, LOCAL_PATH)
    print(f"✓ 已从Drive复制: {DRIVE_PATH}")
else:
    print(f"⚠ Drive里没找到 {DRIVE_PATH}, 请上传或修改路径")
    # 备选: 直接从本地下载
    # !wget -O /content/dataset-b.zip <你的dataset-b下载链接>

# 解压
!mkdir -p /content/dataset-b
!unzip -o -q /content/dataset-b.zip -d /content/

# 验证
!ls /content/dataset-b/dataset/
print("\n=== test_b.jsonl 前2行 ===")
!head -2 /content/dataset-b/dataset/test_b.jsonl | head -c 500

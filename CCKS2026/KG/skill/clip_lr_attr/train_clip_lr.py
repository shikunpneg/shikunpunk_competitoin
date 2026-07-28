"""B榜 任务二 v2.0 - CLIP+LR 属性分类训练脚本

数据: dataset-b/dataset/train.jsonl (100条 t_条目)
底座: CLIP ViT-B/32 (冻结视觉编码器)
输出: models/clip_lr_attr/{artifacts,arch,landscape}_model.pkl

用法: python skill/clip_lr_attr/train_clip_lr.py
"""
import os, sys, json, io, time
from collections import Counter
import numpy as np
import torch
from PIL import Image
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from sklearn.multioutput import MultiOutputClassifier
import joblib
import warnings
warnings.filterwarnings('ignore')

# ===== 路径 =====
BASE = r"E:\ccks\KG"
TRAIN_PATH = f"{BASE}/dataset-b/dataset/train.jsonl"
MODEL_DIR = f"{BASE}/models/clip_lr_attr"
IMG_CACHE = f"{BASE}/images_b/train"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(IMG_CACHE, exist_ok=True)

CLIP_MODEL = "ViT-B/32"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Device] {device}", flush=True)


# ===== CLIP 加载 =====
def load_clip():
    try:
        import clip
    except ImportError:
        print("[Err] pip install git+https://github.com/openai/CLIP.git", flush=True)
        sys.exit(1)
    model, preprocess = clip.load(CLIP_MODEL, device=device)
    for p in model.parameters():
        p.requires_grad = False
    return model, preprocess


# ===== 图片下载 =====
def download_image(url, save_path, max_retry=3):
    if os.path.exists(save_path) and os.path.getsize(save_path) > 1000:
        return True
    for attempt in range(max_retry):
        try:
            r = requests.get(url, timeout=20, headers={'User-Agent': 'Mozilla/5.0'})
            if r.status_code == 200 and len(r.content) > 1000:
                with open(save_path, 'wb') as f:
                    f.write(r.content)
                return True
        except Exception as e:
            time.sleep(2)
    return False


# ===== 特征提取 =====
@torch.no_grad()
def extract_features(model, preprocess, image_paths, batch_size=16):
    """批量提取CLIP视觉特征"""
    features = []
    valid_idx = []
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i+batch_size]
        imgs = []
        for j, p in enumerate(batch_paths):
            try:
                img = Image.open(p).convert('RGB')
                imgs.append(preprocess(img))
            except Exception as e:
                imgs.append(torch.zeros(3, 224, 224))
        batch = torch.stack(imgs).to(device)
        feat = model.encode_image(batch)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        features.append(feat.cpu().numpy())
        valid_idx.extend(range(i, i+len(batch_paths)))
    return np.vstack(features)


# ===== 数据准备 =====
def load_train_data():
    samples = []
    with open(TRAIN_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            d = json.loads(line.strip())
            if 'passage' not in d and 'media_paths' in d:
                samples.append(d)
    print(f"[Data] 训练集 {len(samples)} 条 (type分布: {Counter(s.get('type') for s in samples)})", flush=True)
    return samples


def get_type_attr_keys(entity_type):
    """根据type返回所有需要预测的字段"""
    if entity_type == 'artifacts':
        return {
            'type_name': 'artifacts_type.type_name',
            'sub_type': 'artifacts_type.sub_type',
            'visual_features': 'visual_features[].specific_feature'
        }
    elif entity_type == 'architectural_spot':
        return {
            'type_name': 'architectural_type.type_name',
            'sub_type': 'architectural_type.sub_type',
            'style_name': 'architectural_style.style_name',
            'sub_style': 'architectural_style.sub_style',
            'visual_features': 'visual_features[].specific_feature'
        }
    elif entity_type == 'landscape':
        return {
            'type_name': 'landscape_type.type_name',
            'sub_type': 'landscape_type.sub_type',
            'sub_style': 'landscape_style[].sub_style',
            'visual_features': 'visual_features[].specific_feature'
        }
    return {}


def extract_label(s, attr_path, entity_type):
    """从sample的target_attrs中按attr_path提取标签"""
    ta = s.get('target_attrs', {})
    parts = attr_path.replace('[]', '').split('.')
    cur = ta
    for p in parts:
        if isinstance(cur, list):
            if not cur: return None
            cur = cur[0].get(p, None) if isinstance(cur[0], dict) else None
        elif isinstance(cur, dict):
            cur = cur.get(p, None)
        else:
            return None
        if cur is None: return None
    if isinstance(cur, list):
        return [c for c in cur if c]
    return [cur] if cur else []


# ===== 主训练 =====
def main():
    print(f"\n=== 任务二 v2.0: CLIP+LR 训练 ===", flush=True)

    model, preprocess = load_clip()
    samples = load_train_data()

    # 按type分组
    by_type = {'artifacts': [], 'architectural_spot': [], 'landscape': []}
    for s in samples:
        t = s.get('type')
        if t in by_type:
            by_type[t].append(s)

    # 1. 下载所有训练集图片
    print(f"\n[Step 1] 下载训练集图片...", flush=True)
    img_paths = []
    for s in samples:
        url = s.get('media_paths', '').split(';')[0].strip()
        if not url: continue
        # 文件名用id
        fn = f"{IMG_CACHE}/{s['id']}.jpg"
        if download_image(url, fn):
            img_paths.append(fn)
        else:
            img_paths.append(None)
    print(f"  下载完成: {sum(1 for p in img_paths if p)}/{len(img_paths)}", flush=True)

    # 2. 提取所有图片特征
    print(f"\n[Step 2] 提取CLIP特征...", flush=True)
    valid_paths = [p for p in img_paths if p]
    if not valid_paths:
        print("[Err] 无有效图片, 训练失败", flush=True)
        return
    features = extract_features(model, preprocess, valid_paths)
    print(f"  特征shape: {features.shape}", flush=True)

    # 3. 按type训练3个模型
    print(f"\n[Step 3] 按type训练分类器...", flush=True)
    all_models = {}
    all_encoders = {}

    feat_idx = 0
    for entity_type, type_samples in by_type.items():
        if not type_samples: continue
        print(f"\n  --- {entity_type} ({len(type_samples)}条) ---", flush=True)

        # 收集该type的有效样本和特征
        type_features = []
        type_data = []
        for s in type_samples:
            sid = s['id']
            ip = f"{IMG_CACHE}/{sid}.jpg"
            if ip in valid_paths:
                idx = valid_paths.index(ip)
                type_features.append(features[idx])
                type_data.append(s)
        if not type_data: continue
        X = np.array(type_features)

        # 训练该type的所有属性
        attr_keys = get_type_attr_keys(entity_type)
        type_models = {}
        type_encoders = {}

        for attr_name, attr_path in attr_keys.items():
            # 收集标签
            y_raw = []
            valid_X = []
            for i, s in enumerate(type_data):
                labels = extract_label(s, attr_path, entity_type)
                if labels and len(labels) > 0:
                    y_raw.append(labels)
                    valid_X.append(X[i])
            if not y_raw: continue

            X_attr = np.array(valid_X)
            is_multilabel = (attr_name == 'visual_features') or any(isinstance(y, list) and len(y) > 1 for y in y_raw)

            if is_multilabel:
                # 多标签
                mlb = MultiLabelBinarizer()
                y_enc = mlb.fit_transform(y_raw)
                if y_enc.shape[1] < 2:
                    print(f"    {attr_name}: 跳过 (类别<2)", flush=True)
                    continue
                clf = MultiOutputClassifier(
                    LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced', random_state=42),
                    n_jobs=1
                )
                clf.fit(X_attr, y_enc)
                type_models[attr_name] = clf
                type_encoders[attr_name] = ('multilabel', mlb)
                print(f"    {attr_name}: {y_enc.shape[1]}个标签, {y_enc.shape[0]}样本", flush=True)
            else:
                # 多分类 (取第一个标签)
                y_single = [y[0] if isinstance(y, list) else y for y in y_raw]
                if len(set(y_single)) < 2:
                    print(f"    {attr_name}: 跳过 (类别<2)", flush=True)
                    continue
                le = LabelEncoder()
                y_enc = le.fit_transform(y_single)
                clf = LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced', random_state=42)
                clf.fit(X_attr, y_enc)
                type_models[attr_name] = clf
                type_encoders[attr_name] = ('label', le)
                print(f"    {attr_name}: {len(le.classes_)}类, {len(y_enc)}样本", flush=True)

        all_models[entity_type] = type_models
        all_encoders[entity_type] = type_encoders

    # 4. 保存
    joblib.dump({
        'models': all_models,
        'encoders': all_encoders,
        'clip_model': CLIP_MODEL
    }, f"{MODEL_DIR}/all_models.pkl")
    print(f"\n[Done] 模型保存: {MODEL_DIR}/all_models.pkl", flush=True)


if __name__ == '__main__':
    main()

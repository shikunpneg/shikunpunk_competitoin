"""B榜 任务二 v2.0 - CLIP+LR 属性分类推理脚本

输入: models/clip_lr_attr/all_models.pkl
数据: dataset-b/dataset/test_b.jsonl (202条 t_条目)
输出: cache_b_v20/t1_xxx.json (target_attrs)

用法: python skill/clip_lr_attr/infer_clip_lr.py
"""
import os, sys, json, time
import numpy as np
import torch
from PIL import Image
import requests
import joblib
import warnings
warnings.filterwarnings('ignore')

BASE = r"E:\ccks\KG"
TEST_PATH = f"{BASE}/dataset-b/dataset/test_b.jsonl"
MODEL_DIR = f"{BASE}/models/clip_lr_attr"
OUT_DIR = f"{BASE}/cache_b_v20"
IMG_CACHE = f"{BASE}/images_b/test"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(IMG_CACHE, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_clip():
    import clip
    ckpt = joblib.load(f"{MODEL_DIR}/all_models.pkl")
    clip_model = ckpt['clip_model']
    model, preprocess = clip.load(clip_model, device=device)
    for p in model.parameters():
        p.requires_grad = False
    return model, preprocess, ckpt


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


@torch.no_grad()
def extract_feature(model, preprocess, img_path):
    try:
        img = Image.open(img_path).convert('RGB')
        x = preprocess(img).unsqueeze(0).to(device)
        feat = model.encode_image(x)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy().flatten()
    except:
        return np.zeros(512)


# ===== Schema 构造 =====
TYPE_KEY_MAP = {
    'artifacts': 'artifacts_type',
    'architectural_spot': 'architectural_type',
    'landscape': 'landscape_type'
}

STYLE_KEY_MAP = {
    'architectural_spot': 'architectural_style',
    'landscape': 'landscape_style'
}


def build_target_attrs(entity_type, predictions, encoders):
    """根据LR预测结果构造B榜格式的target_attrs"""
    result = {}

    # 1. 主type (type_name + sub_type)
    main_key = TYPE_KEY_MAP.get(entity_type)
    if main_key:
        type_name = predictions.get('type_name', '未知')
        sub_type = predictions.get('sub_type', type_name)
        result[main_key] = {
            'type_name': type_name,
            'sub_type': sub_type
        }

    # 2. 风格
    if entity_type in STYLE_KEY_MAP:
        style_key = STYLE_KEY_MAP[entity_type]
        if entity_type == 'architectural_spot':
            result[style_key] = {
                'style_name': predictions.get('style_name', '未知'),
                'sub_style': predictions.get('sub_style', '未知')
            }
        elif entity_type == 'landscape':
            sub_style = predictions.get('sub_style', '未知')
            if not isinstance(sub_style, list):
                sub_style = [sub_style]
            result[style_key] = [{'style_name': '地域自然带', 'sub_style': sub_style[0]}]

    # 3. visual_features
    vf = predictions.get('visual_features', [])
    if vf:
        result['visual_features'] = [
            {'visual_elements': '造型轮廓', 'specific_feature': f}
            for f in vf[:6]
        ]
    else:
        result['visual_features'] = [
            {'visual_elements': '造型轮廓', 'specific_feature': '传统造型'}
        ]

    return result


def main():
    print(f"\n=== 任务二 v2.0: CLIP+LR 推理 ===", flush=True)
    model, preprocess, ckpt = load_clip()
    classifiers = ckpt['models']
    encoders = ckpt['encoders']
    print(f"  模型: {list(classifiers.keys())}", flush=True)

    # 加载测试集
    test = []
    with open(TEST_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            d = json.loads(line.strip())
            if 'passage' not in d and 'media_paths' in d:
                test.append(d)
    print(f"  测试集: {len(test)} 条", flush=True)

    # 1. 下载所有测试集图片
    print(f"\n[Step 1] 下载测试集图片...", flush=True)
    img_paths = {}
    t0_all = time.time()
    for s in test:
        sid = s['id']
        url = s.get('media_paths', '').split(';')[0].strip()
        if not url: continue
        fn = f"{IMG_CACHE}/{sid}.jpg"
        if download_image(url, fn):
            img_paths[sid] = fn
    print(f"  下载: {len(img_paths)}/{len(test)} 用时{time.time()-t0_all:.1f}s", flush=True)

    # 2. 提取特征
    print(f"\n[Step 2] 提取特征...", flush=True)
    features = {}
    for i, (sid, p) in enumerate(img_paths.items()):
        features[sid] = extract_feature(model, preprocess, p)
        if (i+1) % 50 == 0:
            print(f"  [{i+1}/{len(img_paths)}]", flush=True)

    # 3. 推理
    print(f"\n[Step 3] 推理生成target_attrs...", flush=True)
    for i, s in enumerate(test):
        sid = s['id']
        cf = f"{OUT_DIR}/{sid}.json"
        if os.path.exists(cf): continue

        entity_type = s.get('type', '')
        feat = features.get(sid, np.zeros(512)).reshape(1, -1)

        predictions = {}
        type_clfs = classifiers.get(entity_type, {})
        type_encs = encoders.get(entity_type, {})

        for attr_name, clf in type_clfs.items():
            enc_type, enc = type_encs.get(attr_name, (None, None))
            if enc is None: continue
            try:
                if enc_type == 'multilabel':
                    pred = clf.predict(feat)[0]
                    labels = enc.inverse_transform(pred.reshape(1, -1))[0]
                    predictions[attr_name] = list(labels)
                else:
                    pred = clf.predict(feat)[0]
                    label = enc.inverse_transform([pred])[0]
                    predictions[attr_name] = label
            except Exception as e:
                pass

        target_attrs = build_target_attrs(entity_type, predictions, encoders)
        with open(cf, 'w', encoding='utf-8') as f:
            json.dump({'target_attrs': target_attrs}, f, ensure_ascii=False)

        if (i+1) % 50 == 0 or i < 5:
            print(f"  [{i+1}/{len(test)}] {sid} type={entity_type}: {list(predictions.keys())}", flush=True)

    print(f"\n[Done] 推理完成, 缓存: {OUT_DIR}", flush=True)


if __name__ == '__main__':
    main()

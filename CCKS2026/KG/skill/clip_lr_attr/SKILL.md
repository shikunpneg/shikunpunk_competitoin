# Skill: CLIP + 逻辑回归（子任务二）

> **CCKS 2026 跨模态文旅知识图谱构建 - 子任务二 (40% 权重)**
> 用 CLIP 视觉特征 + 逻辑回归 替代 LLM 瞎猜 type_name/sub_type
> 替代 v1.0 LLM 方案（瞎猜 type，准确率极低）

## 一、核心原理

CLIP（Contrastive Language-Image Pretraining）将图像和文本映射到**同一个向量空间**，图像经过视觉编码器得到向量，文本经过文本编码器得到向量，两者在空间中距离越近表示语义越相似。

子任务二的做法是：**冻结 CLIP 的视觉编码器**，只提取图像特征向量，然后用这些向量训练一个逻辑回归分类器。

**为什么这个方案有效**：
1. CLIP 已经在大规模图文对上预训练，特征空间富含语义信息
2. 冻结参数 = 训练快（只需训练 LR，几秒）
3. LR 在小样本上表现稳定（B 榜训练集仅 100 条）
4. 不需要 GPU 大显存（ViT-B/32 仅 ~150MB）

## 二、数据准备

子任务二的训练数据格式：
```json
{
  "id": "t3_001",
  "entity_name": "宏村",
  "entity_type": "scenic_spot",
  "base_attrs": {"location": "安徽省黄山市黟县"},
  "media_paths": ["images/hongcun_001.jpg", "images/hongcun_002.jpg"],
  "target_attrs": {
    "architectural_style": ["徽派建筑"],
    "visual_features": ["马头墙", "白墙黛瓦"],
    "landscape_type": ["皖南水乡"]
  }
}
```

### 2.1 属性字段与标签类别

| 属性字段 | 可能取值示例 | 分类类型 |
|---------|------------|---------|
| `architectural_style` | 徽派建筑、岭南建筑、闽南建筑... | 多分类 |
| `visual_features` | 马头墙、白墙黛瓦、飞檐翘角... | 多标签分类 |
| `landscape_type` | 皖南水乡、江南园林、山地景观... | 多分类 |

对于**多标签分类**（如 `visual_features` 可能有多个值），需要训练多个二分类器（One-vs-Rest），或使用多标签逻辑回归。

### 2.2 数据预处理

```python
# 为每个属性字段构建训练数据
def prepare_clip_data(raw_data):
    X = []  # 图像特征向量
    y_arch = []  # architectural_style 标签
    y_visual = []  # visual_features 标签（多标签）
    y_landscape = []  # landscape_type 标签

    for sample in raw_data:
        for img_path in sample["media_paths"]:
            # 提取图像特征
            feature = extract_clip_feature(img_path)
            X.append(feature)

            # 提取标签
            y_arch.append(sample["target_attrs"]["architectural_style"][0])
            y_visual.append(sample["target_attrs"]["visual_features"])
            y_landscape.append(sample["target_attrs"]["landscape_type"][0])

    return X, y_arch, y_visual, y_landscape
```

### 2.3 B 榜数据字段映射

⚠️ **本项目 B 榜实际数据字段与通用方案不同**：

| 通用方案字段 | B 榜实际字段 | 处理方式 |
|------------|-------------|---------|
| `architectural_style` | `architectural_style.style_name` | 取字符串 |
| `landscape_type` | `landscape_type.type_name` | 取字符串 |
| `visual_features` | `visual_features[].visual_elements/specific_feature` | 嵌套结构，展平 |
| `entity_type` | `type` (值: architectural_spot/artifacts/landscape) | 三种 type 分别训练 |
| `media_paths` | URL 字符串 | 下载图片或用 CLIP zero-shot |

**B 榜 target_attrs 实际 schema**（artifacts 例子）：
```json
{
  "artifacts_type": {"type_name": "文房用具", "sub_type": "印泥盒"},
  "visual_features": [
    {"visual_elements": "材质质感", "specific_feature": "瓷光"},
    {"visual_elements": "造型轮廓", "specific_feature": "圆形"}
  ]
}
```

→ **训练目标**：
- artifacts: `artifacts_type.type_name`（多分类）+ `visual_features[].specific_feature`（多标签）
- architectural_spot: `architectural_type.type_name` + `architectural_style.style_name` + `visual_features[].specific_feature`
- landscape: `landscape_type.type_name` + `landscape_style[].sub_style` + `visual_features[].specific_feature`

## 三、特征提取（CLIP 视觉编码器）

### 3.1 加载 CLIP 模型

```python
import torch
import clip

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)  # 或 "ViT-B/16"

# 冻结模型参数（不参与训练）
for param in model.parameters():
    param.requires_grad = False
```

**CLIP 模型选择**：

| 模型 | 参数量 | 特征维度 | 推荐场景 |
|------|--------|---------|---------|
| ViT-B/32 | ~151M | 512 | 速度优先（本项目首选） |
| ViT-B/16 | ~151M | 512 | 精度略高 |
| ViT-L/14 | ~428M | 768 | 精度优先 |

### 3.2 提取单张图像特征

```python
from PIL import Image

def extract_clip_feature(image_path):
    # 加载并预处理图像
    image = preprocess(Image.open(image_path)).unsqueeze(0).to(device)

    # 提取特征（不计算梯度）
    with torch.no_grad():
        feature = model.encode_image(image)  # [1, 512] 或 [1, 768]

    # 特征归一化（可选但推荐）
    feature = feature / feature.norm(dim=-1, keepdim=True)

    return feature.cpu().numpy().flatten()  # 转为 1D numpy 数组
```

### 3.3 批量提取（提升效率）

```python
def extract_features_batch(image_paths, batch_size=32):
    features = []
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i+batch_size]
        batch_images = torch.stack([
            preprocess(Image.open(p)) for p in batch_paths
        ]).to(device)

        with torch.no_grad():
            batch_features = model.encode_image(batch_images)
            batch_features = batch_features / batch_features.norm(dim=-1, keepdim=True)

        features.append(batch_features.cpu().numpy())

    return np.vstack(features)
```

## 四、逻辑回归分类器

### 4.1 单属性分类（多分类）

```python
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# 以 architectural_style 为例
le = LabelEncoder()
y_encoded = le.fit_transform(y_arch)  # 将字符串标签转为数字

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

# 训练逻辑回归
clf = LogisticRegression(
    C=1.0,              # 正则化强度
    max_iter=2000,      # 最大迭代次数
    class_weight='balanced',  # 处理类别不平衡
    random_state=42,
    multi_class='multinomial',  # 多分类
    solver='lbfgs'
)
clf.fit(X_train, y_train)

# 评估
accuracy = clf.score(X_test, y_test)
```

### 4.2 多标签属性分类

对于 `visual_features` 这种可能有多个标签的属性，使用 **One-vs-Rest** 策略：

```python
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import MultiLabelBinarizer

# 将多标签转为二进制矩阵
mlb = MultiLabelBinarizer()
y_multilabel = mlb.fit_transform(y_visual)  # shape: [n_samples, n_labels]

# 训练多标签分类器
multi_clf = MultiOutputClassifier(
    LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced'),
    n_jobs=-1
)
multi_clf.fit(X_train, y_multilabel_train)

# 预测
y_pred = multi_clf.predict(X_test)
# 将二进制矩阵还原为标签列表
pred_labels = mlb.inverse_transform(y_pred)
```

### 4.3 超参数调优

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'C': [0.01, 0.1, 1.0, 10.0, 100.0],  # 正则化强度
    'solver': ['lbfgs', 'liblinear'],
}

grid_search = GridSearchCV(
    LogisticRegression(max_iter=2000, class_weight='balanced'),
    param_grid,
    cv=5,
    scoring='f1_macro'
)
grid_search.fit(X_train, y_train)
best_C = grid_search.best_params_['C']
```

## 五、完整 Pipeline

```python
class CLIPLinearProbe:
    def __init__(self, clip_model_name="ViT-B/32"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.preprocess = clip.load(clip_model_name, device=self.device)
        for param in self.model.parameters():
            param.requires_grad = False
        self.classifiers = {}  # 每个属性一个分类器
        self.label_encoders = {}

    def extract_features(self, image_paths):
        """批量提取图像特征"""
        features = []
        for path in image_paths:
            img = self.preprocess(Image.open(path)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                feat = self.model.encode_image(img)
                feat = feat / feat.norm(dim=-1, keepdim=True)
            features.append(feat.cpu().numpy().flatten())
        return np.array(features)

    def train(self, data):
        """训练所有属性的分类器"""
        X = self.extract_features([d["media_paths"][0] for d in data])

        for attr_name in ["architectural_style", "landscape_type"]:
            y = [d["target_attrs"][attr_name][0] for d in data]
            le = LabelEncoder()
            y_enc = le.fit_transform(y)
            clf = LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced')
            clf.fit(X, y_enc)
            self.classifiers[attr_name] = clf
            self.label_encoders[attr_name] = le

        # 多标签属性单独处理
        y_visual = [d["target_attrs"]["visual_features"] for d in data]
        mlb = MultiLabelBinarizer()
        y_vis_enc = mlb.fit_transform(y_visual)
        multi_clf = MultiOutputClassifier(
            LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced')
        )
        multi_clf.fit(X, y_vis_enc)
        self.classifiers["visual_features"] = multi_clf
        self.label_encoders["visual_features"] = mlb

    def predict(self, image_path):
        """对单张图像预测所有属性"""
        feat = self.extract_features([image_path])
        results = {}
        for attr_name, clf in self.classifiers.items():
            pred = clf.predict(feat)
            results[attr_name] = self.label_encoders[attr_name].inverse_transform(pred)[0]
        return results
```

## 六、关键陷阱与解决方案

| 陷阱 | 解决方案 |
|------|---------|
| **单实体多张图片**：一个实体对应多张图 | 提取所有图片特征后取**平均**或**拼接** |
| **图片质量不一**：模糊、光照差 | 使用 CLIP 的预处理已包含标准化（resize+normalize） |
| **类别不平衡**：某些建筑风格样本少 | 使用 `class_weight='balanced'` |
| **特征维度高**：512 或 768 维 | 逻辑回归本身适合高维特征，无需降维 |
| **零样本场景**：测试集出现训练集未见过的属性值 | CLIP 的零样本能力可以作为兜底（用文本 prompt 预测） |
| **B 榜图片是 URL 需先下载**：网络不稳定 | 加 3 次重试，下载失败的用零向量兜底 |
| **训练集太小（100 条）**：LR 容易过拟合 | 用 L2 正则化（C=0.1-1.0），交叉验证 |
| **media_paths 是字符串不是列表** | 用 `split(',')` 或 `;` 分割 |

## 七、项目适配

### 7.1 数据差异

| 通用方案 | 本项目 B 榜 |
|---------|-------------|
| 100+ 实体 | 100 训练实体，202 测试实体 |
| 3 个属性字段 | 嵌套结构（type_name/sub_type/style_name/sub_style/visual_features） |
| 类别固定 | 类别来自训练集，测试集有未知类（用 zero-shot 兜底） |
| 图片本地 | URL 形式 `https://ccks-tianchi.shuwen.com/images/t1_xxx.jpg` |

### 7.2 训练策略（按 type 分别）

**三种 type 训练三个独立模型**：

```
artifacts (45条) → 训练 artifacts_model
  ├─ artifacts_type.type_name: 多分类
  └─ visual_features[].specific_feature: 多标签

architectural_spot (39条) → 训练 arch_model
  ├─ architectural_type.type_name: 多分类
  ├─ architectural_style.style_name: 多分类
  └─ visual_features[].specific_feature: 多标签

landscape (16条) → 训练 landscape_model
  ├─ landscape_type.type_name: 多分类
  ├─ landscape_style[].sub_style: 多分类
  └─ visual_features[].specific_feature: 多标签
```

### 7.3 文件结构

```
E:\ccks\KG\
├── skill/
│   └── clip_lr_attr/                # 本 skill
│       ├── SKILL.md                 # 本文件
│       ├── train_clip_lr.py         # 训练脚本
│       ├── infer_clip_lr.py         # 推理脚本
│       └── model_utils.py           # 共享工具（CLIP加载、特征提取、LR训练）
├── models/
│   └── clip_lr_attr/                # 训练产物
│       ├── artifacts_model.pkl
│       ├── arch_model.pkl
│       ├── landscape_model.pkl
│       └── label_encoders.pkl
├── dataset-b/
│   └── dataset/
│       ├── train.jsonl              # 训练集（100 图像条目）
│       └── test_b.jsonl             # 测试集（202 图像条目）
├── images_b/                        # 下载的测试集图片
└── run_v2.0_clip_lr.py              # 一键运行
```

### 7.4 运行流程

```bash
# 1. 训练（CPU 即可，~2分钟）
python skill/clip_lr_attr/train_clip_lr.py

# 2. 推理并生成提交
python skill/clip_lr_attr/infer_clip_lr.py
# 或一键：
python run_v2.0_clip_lr.py
```

## 八、性能预期

| 指标 | v1.0 (LLM瞎猜) | v2.0 (CLIP+LR) |
|------|----------------|---------------|
| 训练时间 | 0 | ~2 min |
| 推理时间 (202 条) | ~17 min | ~3 min (含图片下载) |
| type_name 准确率 | ~0.20 | **0.40-0.55** |
| visual_features F1 | ~0.15 | **0.30-0.45** |
| 子任务二分数 (估) | ~0.13 | **0.30-0.40** |
| 整体分数贡献 | 0.05 (40%×0.13) | **0.12-0.16** |

**为什么 CLIP+LR 优于 LLM**：
1. **CLIP 真实看了图片**（LLM 瞎猜）
2. **类别预测基于训练集统计**（而非 LLM 自由发挥）
3. **零样本兜底**（CLIP zero-shot 预测未知类）
4. **多标签准确率高**（One-vs-Rest 处理 visual_features 多个值）

## 九、参考资源

- **GitHub 参考**：`leeroopedia/workflow-openai-clip-linear-probe-evaluation`
- **论文**：[CLIP](https://arxiv.org/abs/2103.00020)
- **库**：`openai/CLIP` (GitHub) + `scikit-learn`
- **底座模型**：`ViT-B/32` (OpenAI CLIP)

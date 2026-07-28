# AutoDL 部署指南 — CCKS 关系抽取（方案2：LightGBM 预过滤 + LLM）

## 准备工作

### 需要上传的文件

将这 **6 个文件/目录** 准备好：

```
E:/ccks/KG/
├── run_v_a4_relations.py    # 主脚本（已包含变体 E）
├── vllm_utils.py             # LLM 接口
├── lgb_filter.py             # LightGBM 预过滤工具
├── lgb_filter.pkl            # 训练好的模型（341KB）
├── dataset/                   # 数据目录
│   ├── train.jsonl
│   └── test_a.jsonl
```

---

## 第一步：创建实例

1. 打开 https://www.autodl.com/ → 控制台 → 容器实例 → 创建实例
2. 镜像选择：**PyTorch 2.1.0 Python 3.10 CUDA 12.1**（或类似带 PyTorch 2.x + CUDA 12.x 的镜像）
3. 算力选择：
   - **A100-40GB**（最佳，能跑所有变体包括 B/C/D）
   - **H20-96GB**（次选，需 VLLM_USE_V1=0 + enforce_eager）
   - **A10-24GB**（能用，但只能跑 A/E 变体，B/C/D 因 max_model_len=4096 限制 prompt 超长会失败）
4. 数据盘选 **50GB**（模型权重 18GB + 代码和数据约 1GB）
5. 开机

---

## 第二步：上传文件

### 方式一：scp（推荐）

在本地 PowerShell/终端执行（端口号和域名在 AutoDL 实例页面查看）：

```bash
scp -P 端口号 E:/ccks/KG/run_v_a4_relations.py root@域名:/root/autodl-tmp/ccks/
scp -P 端口号 E:/ccks/KG/vllm_utils.py root@域名:/root/autodl-tmp/ccks/
scp -P 端口号 E:/ccks/KG/lgb_filter.py root@域名:/root/autodl-tmp/ccks/
scp -P 端口号 E:/ccks/KG/lgb_filter.pkl root@域名:/root/autodl-tmp/ccks/
scp -P 端口号 -r E:/ccks/KG/dataset root@域名:/root/autodl-tmp/ccks/
```

### 方式二：压缩包一次搞定

```bash
# 本地打包
cd E:/ccks/KG
tar czf ccks_code.tar.gz run_v_a4_relations.py vllm_utils.py lgb_filter.py lgb_filter.pkl dataset/

# scp 上传
scp -P 端口号 ccks_code.tar.gz root@域名:/root/autodl-tmp/

# 服务器上解压
ssh -p 端口号 root@域名
mkdir -p /root/autodl-tmp/ccks
tar xzf /root/autodl-tmp/ccks_code.tar.gz -C /root/autodl-tmp/ccks/
```

---

## 第三步：下载模型权重

```bash
# 在 AutoDL 实例的终端中执行

# 设置镜像
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-tmp/huggingface

# 安装 huggingface-cli（如果镜像没带）
pip install -U "huggingface_hub[cli]"

# 下载 Qwen2.5-32B-Instruct-AWQ（约 18GB，5-10 分钟）
huggingface-cli download Qwen/Qwen2.5-32B-Instruct-AWQ \
  --local-dir /root/autodl-tmp/models/Qwen2.5-32B-Instruct-AWQ \
  --local-dir-use-symlinks False
```

验证完整性：

```bash
ls -lh /root/autodl-tmp/models/Qwen2.5-32B-Instruct-AWQ/
# 应有 5 个 model-0000x-of-00005.safetensors 分片（~18GB）
```

---

## 第四步：安装依赖

> **⚠️ 重要**：以下版本组合经实测验证，直接复制执行即可。不要混用不同方案的版本。

### 基础包（三个方案通用）

```bash
pip install lightgbm scikit-learn jieba accelerate
```

### 模型加载（三选一）

`vllm_utils.py` 支持自动切换：vLLM → transformers 回退。你只需选择一个方案安装，代码会自动识别可用引擎。

---

#### 方案 A：vLLM（速度最快，推荐）

```bash
# 1. 升级 PyTorch（AutoDL 默认 2.1.x → 2.4.0）
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121

# 2. 安装 vLLM 0.6.3.post1（不指定 transformers 版本，让 pip 自动解析）
#    vLLM 0.6.3.post1 自带 transformers>=4.45 约束，会自动装兼容版本
#    注：vLLM 0.8.x 需要 torch>=2.6，不适合本环境
pip install vllm==0.6.3.post1

# 3. 清理冲突
pip uninstall tensorflow -y

# 4. 设置环境变量（A10/H20 必须禁用 V1 引擎）
export VLLM_USE_V1=0
```

持久化环境变量（避免每次新终端都 export）：
```bash
echo 'export VLLM_USE_V1=0' >> ~/.bashrc
```

---

#### 方案 B：transformers + autoawq（稳定，无需升 torch）

```bash
# autoawq 0.2.5 依赖 Triton 2.1，与 AutoDL PyTorch 2.1.0 自带版本兼容
# transformers 4.38.2 支持 Qwen2.5 且与 autoawq 0.2.5 已验证兼容
pip install transformers==4.38.2 autoawq==0.2.5
```

---

#### ~~方案 C：transformers + bitsandbytes（已废弃，不适用 32B 模型）~~

**❌ 为什么不可行**：AWQ 权重文件存储的是 int4 分组量化后的参数，bitsandbytes 无法直接加载。改用原始 FP16 模型（`Qwen2.5-32B-Instruct`）需要 ~60GB+，AutoDL 50GB 数据盘装不下，A10 24GB 显存也放不下。此方案删掉。

---

### 方案选择速查

| 你的环境 | 推荐方案 | 理由 |
|---------|---------|------|
| AutoDL 新开实例 | **方案 A**（vLLM） | 速度最快，升级一次 torch 即可 |
| 不想升 torch 或 PAI DSW | **方案 B**（autoawq） | PyTorch 2.1 原地可用，PAI 镜像兼容 |

---

### 验证安装

```bash
python -c "
# 确认 PyTorch 版本
import torch
print(f'torch {torch.__version__}')

# 测试 vLLM
try:
    import vllm; print(f'vLLM {vllm.__version__} OK')
except Exception:
    print('vLLM 未安装')

# 测试 autoawq
try:
    import awq; print('autoawq OK')
except Exception:
    print('autoawq 未安装')

# 测试基础包
import lightgbm, sklearn, jieba
print('基础包 OK')
"
```

### 常见依赖报错及解决

| 报错 | 原因 | 解决 |
|------|------|------|
| `module 'triton.language' has no attribute 'interleave'` | autoawq 新版与 Triton 3.x 不兼容 | 用方案 B：`autoawq==0.2.5` 配 Triton 2.1 |
| `Qwen2Tokenizer has no attribute all_special_tokens_extended` | transformers 版本太旧（<4.37） | 方案 A 用 4.44.0，方案 B 用 4.38.2 |
| `module 'numpy' has no attribute 'float'` | numpy 2.x 兼容问题 | `pip install "numpy<2"` |
| `CUDA error: no kernel image for device` | vLLM V1 引擎不兼容 A10 | `export VLLM_USE_V1=0` |
| `RuntimeError: Expected all tensors to be on the same device` | device_map 缺 accelerate | `pip install accelerate` |
| `undefined symbol: _ZNK3c1010TensorImpl8versionEv` | torch 版本与编译时不一致 | 方案 A 严格按 `torch 2.4.0 + cu121` |
| `CUDA error: CUBLAS_STATUS_NOT_INITIALIZED` | 显存不足 | 检查 max_model_len、gpu_memory_utilization |

---

## 第五步：运行

### 路径配置

`run_v_a4_relations.py` 顶部有 `BASE = "/root/ccks"`。如果文件上传到了 `/root/autodl-tmp/ccks/`，有 2 种选择：

**方案 A（推荐）**：创建软链接，不改脚本

```bash
ln -s /root/autodl-tmp/ccks /root/ccks
```

**方案 B**：直接改脚本 BASE 路径为 `/root/autodl-tmp/ccks`

### 执行

脚本支持两种模式：

```bash
# 模式1: 5-fold 交叉验证（对比 A-E 变体）
python run_v_a4_relations.py --mode cv 2>&1 | tee run_result.log

# 模式2: 测试集推理 + 生成提交文件（选最优变体后使用）
python run_v_a4_relations.py --mode predict --threshold 0.6 2>&1 | tee run_result.log
```

---

## 输出格式

### JSONL（CCKS 标准提交格式）

```json
{"id": "p_376", "entities": ["吕不韦","子楚","赵国",...], "relations": [{"subject":"吕不韦","description":"帮助","object":"子楚"},...]}
```

### CSV（用于人工查看/Excel 分析）

| id | subject | description | object |
|----|---------|-------------|--------|
| p_376 | 吕不韦 | 帮助为质于赵国的秦国王孙异人被立为太子 | 子楚 |
| p_376 | 吕不韦 | 花费500金给异人在邯郸开展奢侈外交 | 子楚 |

`--mode predict` 会同时生成 `submit_e_lgb.jsonl` 和 `submit_e_lgb.csv` 两个文件。

---

## 耗时估算

基于 PAI DSW A10-24GB + Qwen2.5-32B-AWQ 实测数据：

### 模型加载（一次性）

| 阶段 | 耗时 |
|-----|------|
| transformers 加载权重 + tokenizer | ~60s |
| vLLM 加载权重 + 初始化引擎 | ~45s |
| CUDA graph 捕获 | ~30s |

### 推理速度

| 操作 | 耗时 |
|-----|------|
| 单条 prompt 推理（输入 ~800 tok → 输出 ~500 tok） | **20-30s** |
| LightGBM 预过滤（18维特征 × 870对） | < **0.1s** |
| jieba 实体提取 | < **0.1s** |

### 完整流程

| 任务 | 数据量 | 预估耗时（A10） | 推荐 GPU |
|-----|-------|---------------|---------|
| **5-fold CV 单变体** (A/B/C/D/E) | 5 fold × 5 条 = 25 次推理 | ~**10-12 分钟** | A10 够用 |
| **5-fold CV 全5变体** | 25 × 5 = 125 次 | ~**50-60 分钟** | A10 够用 |
| **5-fold CV 全5变体 (with E)** | 125 + 25 = 150 次 | ~**1-1.2 小时** | A10 够用 |
| **测试集推理**（选最优变体后） | 200 条 | ~**83 分钟** (1.4h) | A10/A100 |
| **完整流程**（CV + 测试集推理） | 150 + 200 = 350 次 | ~**3 小时** | A100 40GB 更稳 |

### GPU 选择建议

| GPU | 单价参考 | CV模式 | Predict模式 | 推荐场景 |
|-----|---------|--------|------------|---------|
| **A10 24GB** | AutoDL ~¥3/h | ✅ 全5变体可跑，但 B/C/D 因 max_model_len 限制会失败，实测只能跑 **A/E** | ✅ 200条 ~1.4h | 快速验证 E 方案 |
| **A100 40GB** | AutoDL ~¥8/h | ✅ 全5变体 | ✅ 速度更快 | 正式跑全部对比 |
| **H20 96GB** | AutoDL ~¥6/h | ✅ 全5变体（需 VLLM_USE_V1=0） | ✅ 最快 | 效率最高

---

## 变体 E 原理

```
输入文本
    ↓
jieba 提取实体列表（最多 30 个）
    ↓
生成所有实体对（最多 30×29 = 870 对）
    ↓
LightGBM 18维特征打分（距离/共现/长度/位置...）
    ↓
保留概率 ≥ 0.6 的候选对（过滤掉约 60% 负样本，保留约 80% 正样本）
    ↓
LLM 判断每个候选对：「有关系吗？什么关系？」
    ↓
输出最终关系列表
```

### 调参

`run_v_a4_relations.py` 中 `lgb_threshold = 0.6`：
- **调低**（0.4-0.5）：更多候选对，Recall 更高
- **调高**（0.7-0.8）：候选对更少，Precision 更高

### 不同 GPU 的兼容性

| GPU | 可跑变体 | 注意 |
|-----|---------|------|
| A100 40GB | A/B/C/D/E 全部 | 无需特殊配置 |
| H20 96GB | A/B/C/D/E 全部 | 需 VLLM_USE_V1=0 + enforce_eager |
| A10 24GB | **A / E** 仅此两个 | B/C/D 的 few-shot prompt 超 4096 会报错 |

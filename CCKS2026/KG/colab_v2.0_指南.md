# Colab 升级方案 v2.0 完整使用指南

## 🎯 目标
最大化LLM参数, 跑Qwen2.5-14B (任务一) + Qwen2.5-VL-7B (任务二), 替换B榜v1.0提交.

## 📋 硬件要求

| 资源 | 推荐配置 | 最低配置 |
|------|---------|----------|
| GPU | Colab Pro A100 40GB | Colab免费 T4 16GB |
| 内存 | 25GB+ | 12GB+ |
| 磁盘 | 50GB+ | 30GB+ |
| 时间 | 约30-40分钟 | 约1.5小时 |

## 🚀 运行步骤

### Step 1: 准备数据集
把 `dataset-b` 文件夹压缩成 zip:
```bash
# 在本地 (PowerShell)
Compress-Archive -Path E:\ccks\KG\dataset-b -DestinationPath E:\ccks\KG\dataset-b.zip
```
然后上传到 Google Drive 的 `MyDrive/KG/dataset-b.zip`.

### Step 2: 创建 Colab Notebook
1. 打开 https://colab.research.google.com
2. 文件 → 新建 Notebook
3. 运行时 → 更改运行时类型 → **T4 GPU** (免费) 或 **A100 GPU** (Pro)
4. 按顺序依次粘贴并运行以下代码块 (每块独立执行):
   - **Cell 1**: 安装依赖 (1分钟)
   - **Cell 2**: 挂载Drive + 解压数据 (30秒)
   - **Cell 3**: 下载模型 (10-20分钟, 14B + 7B)
   - **Cell 4**: 配置 + few-shot准备 (5秒)
   - **Cell 5**: 加载 Qwen2.5-14B (1分钟)
   - **Cell 6**: 任务一 实体关系抽取 (~10分钟, 200条)
   - **Cell 7**: 加载 Qwen2.5-VL-7B (1分钟)
   - **Cell 8**: 任务二 视觉属性抽取 (~20分钟, 202条)
   - **Cell 9**: 合并 + 生成提交 (5秒)
   - **Cell 10**: 下载 (10秒)

## 🔥 相比v1.0的提升

| 维度 | v1.0 (本地Ollama) | v2.0 (Colab) | 提升 |
|------|------------------|-------------|------|
| 任务一模型 | qwen2.5:7b | Qwen2.5-14B | 2倍参数, 1.5倍能力 |
| 任务二 | 不看图(纯文本) | Qwen2.5-VL-7B真看图 | 巨大提升 |
| few-shot | 3个 | 3个 (更精准) | 持平 |
| 速度 | 5秒/条 | 2-3秒/条 (A100) | 2倍 |
| 显存 | 8GB本地 | 40GB A100 | 5倍空间 |

## ⚠️ 注意事项

### 模型路径
下载完成后实际路径可能是:
- `/content/models/models--Qwen--Qwen2.5-14B-Instruct/snapshots/xxx/`
- 修改 Cell 5 和 Cell 7 里的 `MODEL_T1` / `MODEL_T2`

或者用glob:
```python
import glob
MODEL_T1 = glob.glob('/content/models/*Qwen2.5-14B*/*/')[0]
```

### 国内Colab用户
如果 `hf-mirror.com` 慢, 改用ModelScope:
```python
!pip install modelscope
from modelscope import snapshot_download
MODEL_T1 = snapshot_download('qwen/Qwen2.5-14B-Instruct', cache_dir='/content/models')
```

### T4 16GB 显存不够的解决方案
如果 14B 加载 OOM:
1. 改用 Qwen2.5-7B (Cell 5改 `Qwen/Qwen2.5-7B-Instruct`)
2. 或加4bit量化:
```python
from transformers import BitsAndBytesConfig
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                         bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
model_t1 = AutoModelForCausalLM.from_pretrained(MODEL_T1, quantization_config=bnb, device_map="auto")
```

## 📂 关键文件

| 文件 | 作用 |
|------|------|
| `colab_cell1_setup.py` | 依赖安装 |
| `colab_cell2_data.py` | 数据上传 |
| `colab_cell3_models.py` | 模型下载 |
| `colab_cell4_config.py` | 配置 + few-shot |
| `colab_cell5_load_t1.py` | 加载14B |
| `colab_cell6_task1.py` | 任务一执行 |
| `colab_cell7_load_t2.py` | 加载VL-7B |
| `colab_cell8_task2.py` | 任务二执行 (真看图) |
| `colab_cell9_submit.py` | 合并提交 |
| `colab_cell10_download.py` | 下载文件 |

## 🆚 v1.0 vs v2.0 决策建议

- **赶时间**: 用v1.0 (本地Ollama已跑完, 5分钟拿到结果)
- **冲分**: 用v2.0 (Colab 14B+VL-7B, 30分钟拿到更高分)
- **两条都跑**: 用v1.0保底, v2.0冲刺

# CCKS2026 任务六 — AutoDL 执行方案

## 任务概览

| 项目 | 说明 |
|------|------|
| 任务 | 大模型生成文本检测及溯源 |
| 检测 | 三分类: 0=人类 / 1=AI生成 / 2=人机协作 |
| 溯源 | 八分类: 0~7 (GPT/Qwen/DeepSeek/Doubao/Kimi/Gemini/Claude/Grok) |
| 评分 | FinalScore = (Detection Macro-F1 + Source Macro-F1) / 2 |
| 数据 | 训练 98,800 条 / 测试A 12,350 / 测试B 15,000 |
| **截止** | **2026-07-10**（剩余5天） |

---

## AutoDL 环境配置

### 1. 创建实例

在 [AutoDL](https://www.autodl.com) 新建实例：

- **GPU**: A100 (80GB) 或 4090D (推荐A100，32B模型需要)
- **镜像**: PyTorch 2.1.0 + Python 3.10 + CUDA 12.1
- **数据盘**: 至少 50GB
- **计费**: 按量付费，用完关机不扣费

### 2. 上传数据到 AutoDL

在你的本地 Windows 上执行：

```powershell
# 压缩数据 (在 E:\ccks\LLM_classfication 目录)
tar -czf ccks_data.tar.gz train+testA testB
```

然后在 AutoDL Jupyter 或通过 SCP 上传：
```
/root/autodl-tmp/ccks_data.tar.gz
```

解压：
```bash
cd /root/autodl-tmp
tar -xzf ccks_data.tar.gz
mv train+testA testB /root/autodl-tmp/ccks/
```

### 3. 环境准备

在 AutoDL 终端运行一键安装脚本：

```bash
chmod +x autodl_setup.sh
./autodl_setup.sh
```

---

## 执行流程

### 第1步：训练检测模型（3分类）

```bash
python autodl_qwen32b_detect.py
```

- 使用 Qwen2.5-32B + 4-bit QLoRA
- 训练 98,800 条数据
- 输出: `/root/autodl-tmp/ccks/output/detect_model`
- 预计时间: A100 上约 **4-6 小时**

### 第2步：训练溯源模型（8分类）

```bash
python autodl_qwen32b_source.py
```

- 使用 Qwen2.5-32B + 4-bit QLoRA（复用检测模型基座）
- 训练 32,000 条 label=1 数据
- 输出: `/root/autodl-tmp/ccks/output/source_model`
- 预计时间: A100 上约 **2-3 小时**

### 第3步：生成提交文件

```bash
python autodl_generate_submit.py
```

- 加载检测模型 + 溯源模型
- 对测试B（15,000条）生成预测
- 输出: `/root/autodl-tmp/ccks/output/submit.jsonl`

### 第4步：提交到平台

下载 `submit.jsonl` 到本地，在比赛平台提交。

---

## 各文件说明

| 文件 | 说明 |
|------|------|
| `autodl_setup.sh` | 一键安装依赖 |
| `autodl_qwen32b_detect.py` | Qwen2.5-32B 检测模型训练 |
| `autodl_qwen32b_source.py` | Qwen2.5-32B 溯源模型训练 |
| `autodl_generate_submit.py` | 提交文件生成 |
| `README_AUTODL.md` | 本说明文件 |

---

## 显存预估（A100 80GB）

| 阶段 | 显存占用 | 安全余量 |
|------|---------|---------|
| 模型加载 (4-bit) | ~18 GB | ✅ |
| LoRA 参数 | ~0.5 GB | ✅ |
| 优化器 (8-bit) | ~1 GB | ✅ |
| 激活值 (bs=4, len=512) | ~8 GB | ✅ |
| **总计** | **~28 GB** | **非常充裕** |

---

## 如果时间紧急

如果 <48小时，可以走精简流程：

1. 只跑检测模型（第1步），溯源用传统 TF-IDF；或
2. 用 Qwen2.5-14B 代替 32B（训练快一倍）

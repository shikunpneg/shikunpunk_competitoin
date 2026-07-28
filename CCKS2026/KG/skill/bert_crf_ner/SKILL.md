# Skill: BERT + CRF 序列标注（子任务一）

> **CCKS 2026 跨模态文旅知识图谱构建 - 子任务一 (60% 权重)**
> 用 BERT+CRF 替代 LLM+prompt 抽取细粒度实体
> 替代 v1.0 LLM 方案（得分 0.19）的低效问题

## 一、核心原理

**BERT 的作用**：为每个字/词生成**上下文感知的向量表示**。例如，"月沼"在"宏村有月沼"和"月球上有月沼"这两个句子中，BERT 会给"月沼"生成完全不同的向量，因为它能根据左右两侧的上下文动态调整表示。

**CRF 的作用**：在 BERT 输出的基础上，**全局优化整个标签序列**。BERT 单独使用时对每个位置独立分类（Softmax），可能产生"B-实体"后面跟"O"这种不合法的标签跳变。CRF 通过建模**标签之间的转移概率**（如 B 后面必须接 I 或 O，不能接另一个 B），确保整个序列的标签路径是全局最优的。

## 二、数据准备

### 2.1 标签体系：BIO 方案

子任务一要求提取所有细粒度有效实体，采用 **BIO 标注方案**：

| 标签 | 含义 |
|------|------|
| `B-ENTITY` | 实体的**第一个字** |
| `I-ENTITY` | 实体的**后续字**（中间或结尾） |
| `O` | 非实体（普通文本） |

### 2.2 标注示例

训练集原始数据：
```json
{"id": "t2_001", "passage": "宏村是安徽黄山脚下的千年古村", "entities": ["宏村", "安徽", "黄山"]}
```

转换为 BIO 序列标注格式（逐字标注）：
```
宏   B-ENTITY
村   I-ENTITY
是   O
安   B-ENTITY
徽   I-ENTITY
黄   B-ENTITY
山   I-ENTITY
脚   O
下   O
的   O
千   O
年   O
古   O
村   O
```

**关键点**：模型预测时输出的是每个字的标签序列，推理时根据 B-和 I-的连续片段还原出完整的实体字符串。

### 2.3 数据预处理 Pipeline

```python
# 伪代码框架
def prepare_ner_data(raw_data):
    for sample in raw_data:
        text = sample["passage"]
        entities = sample["entities"]  # 实体字符串列表

        # Step 1: 分词/分字（中文按字级别处理）
        chars = list(text)  # ["宏", "村", "是", "安", "徽", ...]

        # Step 2: 为每个字符打 BIO 标签
        labels = ["O"] * len(chars)
        for entity in entities:
            # 在文本中找到实体的起止位置
            start, end = find_span(text, entity)
            labels[start] = "B-ENTITY"
            for i in range(start+1, end):
                labels[i] = "I-ENTITY"

        # Step 3: 构造训练样本
        yield {"tokens": chars, "labels": labels}
```

## 三、模型架构

```
输入文本: "宏村是安徽黄山脚下的千年古村"
    ↓
BERT Tokenizer → token_ids + attention_mask
    ↓
BERT 编码器 → [CLS] h1 h2 h3 ... hN [SEP]  (每个 token 对应一个向量)
    ↓
线性投影层 → 将 768 维映射到 标签类别数（3 种：B-ENTITY, I-ENTITY, O）
    ↓
CRF 层 → 全局最优标签序列解码（维特比算法）
    ↓
输出: ["B-ENTITY", "I-ENTITY", "O", "B-ENTITY", "I-ENTITY", ...]
    ↓
还原实体: ["宏村", "安徽", "黄山"]
```

### 3.1 BERT 部分（HuggingFace 实现）

```python
from transformers import AutoModel, AutoTokenizer
import torch.nn as nn

class BertNER(nn.Module):
    def __init__(self, num_labels):
        super().__init__()
        self.bert = AutoModel.from_pretrained("bert-base-chinese")
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
```

**模型选择建议**：
- 中文场景推荐使用 `bert-base-chinese` 或 `chinese-bert-wwm-ext`
- 参数规模 ~110M，本地可运行，符合比赛"70B 以下开源模型"的要求
- 本项目使用 `bert-base-chinese`，保存路径 `E:/models/bert-base-chinese/`

### 3.2 CRF 部分（使用 `torchcrf` 库）

```python
from torchcrf import CRF

class BertCrfModel(nn.Module):
    def __init__(self, num_labels):
        super().__init__()
        self.bert = AutoModel.from_pretrained("bert-base-chinese")
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(768, num_labels)
        self.crf = CRF(num_labels, batch_first=True)

    def forward(self, input_ids, attention_mask, labels=None):
        # BERT 编码
        outputs = self.bert(input_ids, attention_mask=attention_mask)
        sequence_output = self.dropout(outputs[0])
        emissions = self.classifier(sequence_output)  # [batch, seq_len, num_labels]

        if labels is not None:
            # 训练：计算 CRF 的负对数似然损失
            loss = -self.crf(emissions, labels, mask=attention_mask.bool())
            return loss
        else:
            # 推理：维特比解码
            predictions = self.crf.decode(emissions, mask=attention_mask.bool())
            return predictions
```

### 3.3 为什么不加 BiLSTM？

有研究指出，BERT 的自注意力机制已经能够捕捉双向上下文信息，**在 BERT 之后接 BiLSTM 可能是冗余的**。直接使用 `BERT + CRF` 即可达到很好的效果，且参数量更小、训练更快。

## 四、训练流程

### 4.1 损失函数

CRF 的损失函数是**负对数似然（Negative Log Likelihood）**：

$$\mathcal{L} = -\log P(y | x)$$

其中 $P(y|x)$ 是所有合法标签序列中，正确答案路径的条件概率。

### 4.2 训练超参数建议

| 参数 | 推荐值 |
|------|--------|
| 学习率 | 2e-5（BERT 部分），1e-3（CRF/分类头） |
| Batch Size | 16 或 32（取决于 GPU 显存） |
| Epochs | 3-5 |
| Warmup | 训练步数的 10% |
| 优化器 | AdamW |
| 最大序列长度 | 256（本项目 B 榜 passage 较短） |
| 训练集大小 | 100 条 |
| 验证集划分 | 训练集 20% 留出 |

### 4.3 训练代码框架

```python
from transformers import Trainer, TrainingArguments

training_args = TrainingArguments(
    output_dir="./ner_model",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=3,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    logging_steps=10,
    warmup_ratio=0.1,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator,
)

trainer.train()
```

**注意**：由于 CRF 的自定义损失函数，直接使用 HuggingFace 的 Trainer 可能需要做一些适配。本项目采用**自行编写训练循环**以确保 CRF 正确处理 padding 和 attention mask。

## 五、推理与后处理

```python
def predict_entities(model, tokenizer, text, device="cuda"):
    # Step 1: 编码
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Step 2: 模型推理（CRF 维特比解码）
    with torch.no_grad():
        pred_tags = model(**inputs)  # 返回标签序列

    # Step 3: 将标签 ID 还原为标签名
    id_to_label = {0: "O", 1: "B-ENTITY", 2: "I-ENTITY"}
    tags = [id_to_label[idx] for idx in pred_tags[0]]

    # Step 4: 根据 BIO 标签还原实体
    entities = []
    current_entity = ""
    for char, tag in zip(text, tags):
        if tag.startswith("B-"):
            if current_entity:
                entities.append(current_entity)
            current_entity = char
        elif tag.startswith("I-"):
            current_entity += char
        else:  # "O"
            if current_entity:
                entities.append(current_entity)
                current_entity = ""
    if current_entity:
        entities.append(current_entity)

    return entities
```

## 六、关键陷阱与解决方案

| 陷阱 | 解决方案 |
|------|---------|
| **标签 padding 问题**：CRF 不能处理 -1 填充值 | 使用 `attention_mask` 来屏蔽 padding 位置，或使用 `pad_token_label_id` 替代 |
| **实体嵌套**：如"徽派建筑"包含"建筑" | 按最长匹配原则，只标注完整实体"徽派建筑" |
| **实体跨标点**：如"西湖·断桥" | 按原始文本的字符序列连续标注 |
| **重复实体**：同一实体出现多次 | 模型会标注所有出现位置，后处理时去重 |
| **训练集太小（100 条）**：容易过拟合 | 用数据增强：同义实体替换；用早停；减小 epochs 到 3 |
| **O 标签过多导致类别不平衡**：负样本太多 | 用加权 CRF；或用 focal loss 替代 |
| **训练集 entities 不在 passage 中**：模糊匹配失败 | 用最长公共子序列（LCS）回退匹配 |

## 七、项目适配

### 7.1 数据差异

| 通用方案 | 本项目 B 榜 |
|---------|-------------|
| 任意 passage + entities | passage 来源文旅领域，entities 平均 25.2 个/段 |
| 单条长度不限 | passage 平均 ~400 字，截断 256 字符 |
| 多类型实体 | **单类型 ENTITY**（细粒度文旅实体，不区分人名/地名） |

### 7.2 文件结构

```
E:\ccks\KG\
├── skill/
│   └── bert_crf_ner/                # 本 skill
│       ├── SKILL.md                 # 本文件
│       ├── train_bert_crf.py        # 训练脚本
│       ├── infer_bert_crf.py        # 推理脚本
│       └── predict_utils.py         # 共享工具（BIO 标注、实体还原）
├── models/
│   └── bert_crf_ner/                # 训练产物
│       ├── best_model.pt            # 最优模型
│       └── config.json              # 标签配置
├── dataset-b/
│   └── dataset/
│       ├── train.jsonl              # 训练集（100 passage）
│       └── test_b.jsonl             # 测试集（200 passage）
└── run_v2.0_bert_crf.py             # 一键运行（训练+推理+提交）
```

### 7.3 运行流程

```bash
# 1. 训练（在 GPU 环境，~5分钟）
python skill/bert_crf_ner/train_bert_crf.py

# 2. 推理并生成提交
python skill/bert_crf_ner/infer_bert_crf.py
# 或一键：
python run_v2.0_bert_crf.py
```

## 八、性能预期

| 指标 | v1.0 (LLM) | v2.0 (BERT-CRF) |
|------|-----------|-----------------|
| 训练时间 | 0 | ~5 min |
| 推理时间 (200 条) | ~17 min (Ollama) | ~2 min (GPU) / ~10 min (CPU) |
| Precision (估) | 0.30 | **0.50-0.65** |
| Recall (估) | 0.20 | **0.45-0.60** |
| F1 (估) | 0.24 | **0.48-0.62** |
| 整体分数 (估) | 0.19 | **0.30-0.45** |

**为什么 BERT-CRF 优于 LLM**：
1. **专门训练的模型**对实体边界识别更准（CRF 全局最优）
2. **可重复**（LLM 有随机性，同一输入多次结果不同）
3. **速度快 8-30 倍**（无需大模型推理）
4. **无需 GPU 显存 4-8GB**（仅 400MB）
5. **任务一 60% 权重提升 → 整体分数大幅提升**

## 九、参考资源

- **GitHub 参考**：`liwenju0/chinese_ner_bert_lstm_crf`、`Htring/BERT-BiLSTM-CRF_PL`
- **论文**：[BERT+CRF for Sequence Labeling](https://arxiv.org/abs/1908.04913)
- **库**：`transformers` (HuggingFace) + `torchcrf` (PyTorch CRF)
- **底座模型**：`bert-base-chinese` (HuggingFace `bert-base-chinese`)

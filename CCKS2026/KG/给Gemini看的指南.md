# 🤖 给Gemini看的完整指南 (CCKS B榜 v2.0)

## 📌 项目背景

我正在参加 **CCKS 2026 跨模态文旅知识图谱构建** 评测的B榜比赛。需要提交两个子任务的预测结果:

| 子任务 | 数据 | 我的方案 |
|--------|------|---------|
| **子任务一 (60%权重)** | 200条passage文本 → 抽取实体+关系 | Qwen2.5-14B-Instruct + few-shot |
| **子任务二 (40%权重)** | 202张图片 → 抽取target_attrs结构化属性 | Qwen2.5-VL-7B-Instruct + few-shot |

## 🎯 目标

用 **Colab + Qwen2.5-14B + Qwen2.5-VL-7B** 替换我之前本地Ollama qwen2.5:7b的方案, 提升分数.
当前v1.0方案文件: `E:\ccks\KG\dataset-b\dataset\submit_v1.0.csv`

## 📂 关键文件清单

| 文件 | 用途 | 路径 |
|------|------|------|
| **主Notebook** | 完整Colab方案, 直接上传运行 | `E:\ccks\KG\CCKS_B榜_v2.0.ipynb` (381KB) |
| 训练集 | 100条子任务二 + 100条子任务一 (B榜train) | `E:\ccks\KG\dataset-b\dataset\train.jsonl` (200条, 562KB) |
| 测试集 | 200+202=402条 (B榜test) | `E:\ccks\KG\dataset-b\dataset\test_b.jsonl` (305KB) |
| v1.0提交 | 之前方案的结果 | `E:\ccks\KG\dataset-b\dataset\submit_v1.0.csv` |
| v1.0文档 | 旧方案说明 | `E:\ccks\KG\skill\baseline.md` |

## 🏗️ Notebook结构 (12个cell)

```
Cell 1: Markdown标题 + 流程说明
Cell 2: 内嵌train.jsonl (b64+gzip压缩, 自动解压)
Cell 3: 内嵌test_b.jsonl (b64+gzip压缩, 自动解压)
Cell 4: 安装依赖 + GPU检测
Cell 5: 全局配置 + few-shot示例准备
Cell 6: 下载Qwen2.5-14B + Qwen2.5-VL-7B
Cell 7: 加载Qwen2.5-14B (任务一模型)
Cell 8: 任务一执行 (200条passage, 实体关系抽取)
Cell 9: 加载Qwen2.5-VL-7B (任务二模型)
Cell 10: 任务二执行 (202条image, 视觉属性抽取)
Cell 11: 合并 + 生成submit_v2.0.csv/jsonl
Cell 12: 下载 + Drive备份
```

## 📊 数据格式 (JSONL, 每行一个JSON)

### 子任务一 (passage):
```json
{"id": "p_001", "passage": "豫园是上海现存江南明清风格古典园林之一..."}
```
输出需要补:
```json
{"id": "p_001", "passage": "...", "entities": [...], "relations": [...]}
```

### 子任务二 (image):
```json
{"id": "t1_007", "name": "天坛", "type": "architectural_spot", "media_paths": ["https://..."]}
```
输出需要补:
```json
{"id": "t1_007", "type": "architectural_spot", "target_attrs": {"architectural_type": {...}, "visual_features": [...]}}
```

## 🔑 关键技术点

### 1. Few-shot Prompt设计
- 任务一: 从训练集抽3个真实passage→entities/relations对作为示例
- 任务二: 按type(architectural_spot/artifacts/landscape)各抽3个真实target_attrs作为示例

### 2. 子任务一 Prompt模板
```
你是中文实体关系抽取专家。请从给定文本中提取所有命名实体和它们之间的语义关系。
[3个示例]
【任务】文本: {passage}
请严格按JSON格式输出(不要任何解释文字):
{"entities": [...], "relations": [...]}
要求: entities至少15个, relations至少8个, 细粒度, 去重
```

### 3. 子任务二 Prompt模板 (按type)
- architectural_spot: architectural_type + architectural_style + visual_features(≥5)
- artifacts: artifacts_type + visual_features(≥5)
- landscape: landscape_type + landscape_style(≥2) + visual_features(≥5)

### 4. 提交文件格式
- CSV: `id,entities,relations,target_attrs` (QUOTE_ALL, JSON字符串)
- JSONL: 每行一个完整JSON对象
- 文件名带版本号: `submit_v2.0.csv` / `submit_v2.0.jsonl`

## ⚠️ 评测指标

- 子任务一: 实体和关系的F1分数
- 子任务二: target_attrs各字段的F1分数
- 综合: 加权(0.6 / 0.4)总分

## 🚀 我希望Gemini帮我做什么

请帮我**优化Notebook**, 具体来说:

1. **检查代码逻辑**: 是否有bug, prompt是否最优, few-shot示例选择是否合理
2. **提升任务一**: 14B模型能更精准地提取细粒度实体和关系吗? prompt怎么改?
3. **提升任务二**: VL-7B真看图能识别更精准的视觉属性吗? 怎么针对建筑/文物/景观分别优化?
4. **错误处理**: LLM返回非JSON时怎么处理? 长度超限怎么办?
5. **性能**: 怎么加速? 是否能用batch推理? 显存不够怎么办?

## 📈 当前v1.0方案效果

- 任务一: 200条, 平均21.2 entities/7.7 relations (用Ollama qwen2.5:7b)
- 任务二: 202条, 100%有type字段 (用Ollama qwen2.5:7b + 训练集few-shot, 不看图)
- 提交分数: 未知 (我已提交, 等待结果)

## 🎯 v2.0优化方向 (vs v1.0)

1. **模型升级**: 7B → 14B (任务一), 7B文本 → 7B多模态 (任务二)
2. **真看图**: 子任务二用Qwen2.5-VL真实处理图片, 不再纯文本生成
3. **Few-shot更精准**: 任务二按type分别给示例
4. **更长上下文**: 14B支持32K, 任务一可放完整passage

## 💡 Gemini可以给的建议

如果你是AI助手, 请告诉我:
- 怎么让Qwen2.5-14B在中文实体关系抽取上分数更高?
- Qwen2.5-VL-7B在建筑/文物/景观三类图片上分别怎么提prompt?
- 有没有更高效的推理策略 (如batch, quantization)?
- 错误恢复机制怎么设计更鲁棒?

## 📎 附件

- Notebook文件: `E:\ccks\KG\CCKS_B榜_v2.0.ipynb` (381KB)
- 数据文件: `E:\ccks\KG\dataset-b\dataset\*.jsonl`
- 旧方案结果: `E:\ccks\KG\dataset-b\dataset\submit_v1.0.csv`

---

**TL;DR**: 这是一个CCKS比赛的升级方案, 已经把数据嵌入到notebook里, 上传Colab直接运行就能生成更好的提交文件. 主要想问AI怎么优化prompt和推理策略来冲分.

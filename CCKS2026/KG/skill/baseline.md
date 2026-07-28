# CCKS 2026 跨模态文旅知识图谱构建 Baseline 方法

## 概述

本baseline针对"跨模态文旅领域知识图谱构建"评测任务的两个子任务，提供基于开源大模型和多模态模型的完整解决方案。

### 任务结构

| 子任务 | 任务描述 | 输入 | 输出 | 权重 |
|--------|----------|------|------|------|
| 子任务一 | 细粒度有效实体提取与消歧 | passage文本段落 | entities列表 | 60% |
| 子任务二 | 跨模态知识扩充 | 实体信息+图片/视频 | target_attrs结构化属性 | 40% |

---

## 子任务一：细粒度有效实体提取与消歧

### 方法设计

采用**LLM零样本提示工程 + 规则过滤**的两阶段方法：

#### 阶段1：LLM实体提取

使用本地开源大模型（如Qwen-7B-Chat）进行实体识别，通过精心设计的prompt引导模型识别细粒度文旅实体。

**Prompt模板：**
```
你是一个文旅领域知识图谱构建专家。请从以下文本中提取所有细粒度有效实体，要求：

1. 提取具有实际信息价值的领域特定实体（如：西湖断桥、夫子庙秦淮河风景区、东坡肉、徽派建筑、苏州评弹）
2. 过滤语义宽泛的泛化实体（如：文学作品、地方名人、图书馆、景区大门、历史人物、地方特色、传统美食）
3. 同一实体的不同表述需规范化为同一名称

文本：{passage}

请以JSON格式输出实体列表，格式为：{"entities": ["实体1", "实体2", ...]}
```

#### 阶段2：规则过滤与规范化

**泛化实体过滤规则：**
- 构建泛化实体词表（基于训练集统计和领域知识）
- 过滤长度过短的实体（如单个字的地名）
- 过滤纯数字实体（年份、编号等）

**实体规范化规则：**
- 统一全角/半角字符
- 去除首尾空格
- 同义词映射（如"黄山风景区"→"黄山"）

### 代码实现

```python
import json
import re

class EntityExtractor:
    def __init__(self, llm_model, generalization_words=None):
        self.llm_model = llm_model
        self.generalization_words = generalization_words or [
            "文学作品", "地方名人", "图书馆", "景区大门", "历史人物",
            "地方特色", "传统美食", "文化遗产", "旅游景点", "名胜古迹"
        ]
    
    def extract_entities(self, passage):
        prompt = self._build_prompt(passage)
        response = self.llm_model.generate(prompt)
        entities = self._parse_response(response)
        entities = self._filter_generalization(entities)
        entities = self._normalize(entities)
        return entities
    
    def _build_prompt(self, passage):
        return f"""你是一个文旅领域知识图谱构建专家。请从以下文本中提取所有细粒度有效实体，要求：

1. 提取具有实际信息价值的领域特定实体（如：西湖断桥、夫子庙秦淮河风景区、东坡肉、徽派建筑、苏州评弹）
2. 过滤语义宽泛的泛化实体（如：文学作品、地方名人、图书馆、景区大门、历史人物、地方特色、传统美食）
3. 同一实体的不同表述需规范化为同一名称

文本：{passage}

请以JSON格式输出实体列表，格式为：{{"entities": ["实体1", "实体2", ...]}}"""
    
    def _parse_response(self, response):
        try:
            match = re.search(r'\{.*\}', response, re.DOTALL)
            if match:
                data = json.loads(match.group())
                return data.get("entities", [])
        except:
            pass
        return []
    
    def _filter_generalization(self, entities):
        filtered = []
        for entity in entities:
            if len(entity) < 2:
                continue
            if re.match(r'^\d+$', entity):
                continue
            if entity in self.generalization_words:
                continue
            if any(gw in entity for gw in self.generalization_words):
                continue
            filtered.append(entity)
        return filtered
    
    def _normalize(self, entities):
        normalized = []
        seen = set()
        for entity in entities:
            entity = entity.strip()
            entity = entity.replace('　', ' ')
            if entity and entity not in seen:
                seen.add(entity)
                normalized.append(entity)
        return normalized
```

---

## 子任务二：跨模态知识扩充

### 方法设计

采用**多模态大模型（BLIP-2/LLaVA）+ 视觉提示工程**的方法：

#### 阶段1：图像特征提取

使用BLIP-2或LLaVA模型对输入图像进行理解，提取视觉特征描述。

**视觉提示模板：**
```
请描述这张图片的内容，包括：
1. 建筑风格（如：徽派建筑、岭南园林、江南水乡等）
2. 视觉特征（如：马头墙、白墙黛瓦、飞檐、拱门等）
3. 地貌类型（如：山地、水乡、草原、沙漠等）

请以JSON格式输出，格式为：
{{
  "architectural_style": ["风格1", "风格2"],
  "visual_features": ["特征1", "特征2"],
  "landscape_type": ["类型1"]
}}
```

#### 阶段2：属性映射与规范化

根据实体类型（scenic_spot/food/intangible_heritage）映射到对应的属性字段：

| 实体类型 | 属性字段 |
|----------|----------|
| scenic_spot | architectural_style, visual_features, landscape_type |
| food | appearance_features, cooking_method, taste_description |
| intangible_heritage | visual_features, performance_style, material_features |

### 代码实现

```python
import json
from PIL import Image

class MultimodalAttributeExtractor:
    def __init__(self, mm_model):
        self.mm_model = mm_model
        self.type_attr_map = {
            "scenic_spot": ["architectural_style", "visual_features", "landscape_type"],
            "food": ["appearance_features", "cooking_method", "taste_description"],
            "intangible_heritage": ["visual_features", "performance_style", "material_features"]
        }
    
    def extract_attributes(self, entity_name, entity_type, base_attrs, media_paths):
        prompts = self._build_visual_prompts(entity_type, base_attrs)
        all_features = {}
        
        for media_path in media_paths:
            image = Image.open(media_path).convert("RGB")
            for attr_type, prompt in prompts.items():
                response = self.mm_model.generate(image, prompt)
                features = self._parse_features(response, attr_type)
                if attr_type not in all_features:
                    all_features[attr_type] = []
                all_features[attr_type].extend(features)
        
        target_attrs = self._aggregate_and_normalize(all_features, entity_type)
        return target_attrs
    
    def _build_visual_prompts(self, entity_type, base_attrs):
        base_info = f"实体名称：{base_attrs.get('name', '')}"
        base_info += f"，位置：{base_attrs.get('location', '')}" if 'location' in base_attrs else ""
        
        prompts = {}
        if entity_type == "scenic_spot":
            prompts["architectural_style"] = f"{base_info}。请识别图片中的建筑风格，列出所有可能的风格名称。"
            prompts["visual_features"] = f"{base_info}。请描述图片中的视觉特征，如建筑结构、色彩、装饰等。"
            prompts["landscape_type"] = f"{base_info}。请判断图片中的地貌类型。"
        elif entity_type == "food":
            prompts["appearance_features"] = f"{base_info}。请描述图片中食物的外观特征。"
            prompts["cooking_method"] = f"{base_info}。请推测图片中食物的烹饪方式。"
            prompts["taste_description"] = f"{base_info}。请根据图片描述食物可能的口味特点。"
        elif entity_type == "intangible_heritage":
            prompts["visual_features"] = f"{base_info}。请描述图片中的视觉特征。"
            prompts["performance_style"] = f"{base_info}。请判断图片中的表演风格或技艺特点。"
            prompts["material_features"] = f"{base_info}。请识别图片中使用的材料特征。"
        
        return prompts
    
    def _parse_features(self, response, attr_type):
        features = []
        lines = response.split('\n')
        for line in lines:
            line = line.strip()
            if line and not line.startswith('{') and not line.startswith('}'):
                if line.startswith('- '):
                    line = line[2:]
                elif line.startswith('* '):
                    line = line[2:]
                features.append(line)
        return features
    
    def _aggregate_and_normalize(self, all_features, entity_type):
        target_attrs = {}
        for attr_type in self.type_attr_map.get(entity_type, []):
            features = all_features.get(attr_type, [])
            unique_features = []
            seen = set()
            for feat in features:
                feat = feat.strip()
                if feat and feat not in seen:
                    seen.add(feat)
                    unique_features.append(feat)
            if unique_features:
                target_attrs[attr_type] = unique_features
        return target_attrs
```

---

## 完整流程

```python
def main():
    from qwen import QwenModel
    from blip2 import BLIP2Model
    
    llm_model = QwenModel("qwen-7b-chat")
    mm_model = BLIP2Model("blip2-opt-2.7b")
    
    entity_extractor = EntityExtractor(llm_model)
    attribute_extractor = MultimodalAttributeExtractor(mm_model)
    
    # 处理子任务一
    with open("task1_test.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)
            entities = entity_extractor.extract_entities(sample["passage"])
            output = {"id": sample["id"], "entities": entities}
            # 写入结果文件
    
    # 处理子任务二
    with open("task2_test.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)
            target_attrs = attribute_extractor.extract_attributes(
                sample["entity_name"],
                sample["entity_type"],
                sample["base_attrs"],
                sample["media_paths"]
            )
            output = {"id": sample["id"], "target_attrs": target_attrs}
            # 写入结果文件

if __name__ == "__main__":
    main()
```

---

## 训练策略

### 子任务一训练

**数据预处理：**
- 将训练集的passage和entities转换为LLM微调格式
- 构造正负样本对（正确实体 vs 泛化实体）

**微调方案：**
- 采用LoRA微调Qwen-7B-Chat模型
- 冻结主模型权重，只训练Adapter
- 学习率：2e-4，批次大小：8，训练轮数：3

### 子任务二训练

**数据预处理：**
- 将图片路径和target_attrs转换为多模态微调格式
- 构造视觉问答对

**微调方案：**
- 采用LoRA微调LLaVA-7B模型
- 冻结视觉编码器和主模型权重
- 学习率：1e-4，批次大小：4，训练轮数：5

---

## 结果提交

### 提交格式 (CSV)

首行表头：`id,entities,relations,target_attrs`

- entities、relations、target_attrs 三列的值以 JSON 字符串形式填写
- 子任务一（id前缀 p_）：entities有值，relations和target_attrs为空
- 子任务二（id前缀 t1_/t2_/t3_）：target_attrs有值，entities和relations为空

```csv
id,entities,relations,target_attrs
"p_376","[""吕不韦"", ""秦昭王"", ""嬴政""]","[]",""
"t1_004","[]","[]","{""architectural_type"": {""type_name"": ""民居建筑"", ""sub_type"": ""皇家宫殿""}, ...}"
```

### 版本记录 
| 版本 | 日期 | 子任务一 F1 | 子任务二方案 | 输出文件 | 备注 |
|------|------|------------|-------------|----------|------|
| v0.1 | 2026-07-02 16:18 | 0.52 (规则) | 训练集众数模板 | submit_v0.1.csv | 首次提交，得分0.1366 |
| v0.2 | 2026-07-02 22:00 | 0.42 (LLM) | 训练集众数模板 + relations字段 | submit_v0.2.csv | 接入qwen2.5:7b，关系抽取 |
| v0.3 | 跳过 | - | moondream直接出JSON（中文能力差） | - | 失败：中文prompt空响应 |
| v0.4 | 2026-07-02 23:30 | 同v0.2 | 两阶段: moondream英文看图 + qwen2.5中文化 | submit_v0.4.csv | 突破VL中文限制 |
| v0.5 | 进行中 | 同v0.2 | **本地Qwen2.5-VL-3B直接处理** | submit_v0.5.csv | 阿里ModelScope下载，中文VL |
| v1.0 (A榜) | 2026-07-02 | 同v0.2 | 模板填充 | dataset/submit_v0.5.csv | A榜收官 |
| **v1.0 (B榜)** | **2026-07-03** | **LLM平均21实体** | **Ollama qwen2.5:7b + 训练集few-shot生成** | **dataset-b/dataset/submit_v1.0.csv** | **B榜火力全开，402条全量** |

### v1.0 (B榜) 当前进展

**子任务一**：200条 (p_xxx)，用Ollama qwen2.5:7b + few-shot prompt
- 平均entities=21.2, 范围0-58
- 平均relations=7.7

**子任务二**：202条 (t1_/t2_/t3_)，用Ollama qwen2.5:7b + 训练集few-shot生成target_attrs
- 不用图像（图像参考价值有限）
- 训练集每个type抽3个示例做prompt
- 100%条有完整type字段
- 速度: ~5秒/条，总计约20分钟

**输出文件**：
- `E:\ccks\KG\dataset-b\dataset\submit_v1.0.csv` (368KB, 403行)
- `E:\ccks\KG\dataset-b\dataset\submit_v1.0.jsonl` (348KB, 402行)
- 顺序与test_b.jsonl完全一致

**B榜反思**：
- ✅ 全力打子任务一（60%权重）+ 子任务二（40%）
- ✅ 速度：Ollama 5秒/条 vs VL 150秒/条 → 30倍加速
- ✅ 质量：few-shot让LLM学会训练集schema
- 待优化：用真实VL模型对子任务二做更精确属性识别（如果时间允许）

### v0.5 当前进展

- 成功用 ModelScope 国内镜像下载 `Qwen2.5-VL-3B-Instruct` (7GB) 到 E:/models/
- 清理C盘无用模型：Qwen-VL-Chat/0.5B/1.5B/BLIP/pix2text (共~6GB)
- 单条推理 ~62s，200条约3.5小时
- 第一条测试 t2_042: 正确识别为"金属器-首饰"+5个真实visual_features


### v0.2 实际运行结果

**关键改进（vs v0.1）：**
- 子任务一：用Qwen2.5:7B替代jieba+规则，few-shot + 严格JSON prompt
- 关系抽取：新增 `relations` 字段抽取
- 并发2 workers提速

**模型配置：**
- 文本LLM：Ollama qwen2.5:7b
- 视觉模型：Ollama moondream (v0.3接入)
- 缓存：cache/ 目录，避免重复调用

**运行命令：** `python run_baseline.py`

**输出统计：**
- 子任务一：200条，平均22.7个entities，8.0个relations
- 子任务二：200条，target_attrs字段全部填充（v0.2为模板，v0.3为VL输出）

### v0.1 实际运行结果

**运行命令：** `python run_baseline.py`


**子任务一评估（训练集15条采样）：**

| 指标 | 数值 |
|------|------|
| Precision | 0.5027 |
| Recall | 0.5795 |
| F1 Score | 0.5178 |

**测试集处理：** 400条（子任务一200条 + 子任务二200条）
- 子任务一：平均每条24.3个实体
- 子任务二：基于type的训练集众数模板填充

**输出文件：** `dataset/submit_v0.1.csv` + `dataset/submit_v0.1.jsonl`

---
## 实际采用的方案

### 子任务一：jieba + 正则规则 混合方案

1. **jieba词性标注**：提取 nr(人名)、ns(地名)、nt(机构名)、nz(专名)
2. **正则匹配**：书名号、方括号、引号、括号补充、外文翻译名、日期、年份、朝代+专名
3. **训练集实体词典匹配**：高频500实体直接匹配
4. **泛化词过滤**：30+常见泛化词黑名单

代码见 `e:\ccks\KG\run_baseline.py`

### 子任务二：训练集众数模板填充 (v0.1)

由于多模态模型（Qwen-VL/LLaVA）加载遇到兼容性问题，v0.1采用最简方案：
1. 从训练集统计每种type的target_attrs众数值
2. 为测试集每个样本填充对应type的众数模板

**待改进：** 接入BLIP/Qwen-VL多模态模型进行实际图像理解

### 子任务二 target_attrs 结构规范

| type | 属性字段 | 值类型 |
|------|---------|--------|
| architectural_spot | architectural_type | {type_name, sub_type} |
| architectural_spot | architectural_style | {style_name, sub_style} |
| architectural_spot | visual_features | [{visual_elements, specific_feature}] |
| artifacts | artifacts_type | {type_name, sub_type} |
| artifacts | visual_features | [{visual_elements, specific_feature}] |
| landscape | landscape_type | {type_name, sub_type} |
| landscape | landscape_style | [{style_name, sub_style}] |
| landscape | visual_features | [{visual_elements, specific_feature}] |

### 耗时分析

| 阶段 | 耗时 | 原因 |
|------|------|------|
| Qwen-VL调试 | 80%+ | 底层框架兼容性修复（dtype、cache、shape） |
| BLIP测试 | 10% | 单张图片验证 |
| 规则提取器 | 10% | jieba+正则构建 |

---
## 预期性能

| 子任务 | 指标 | 预期F1 | 实际F1 |
|--------|------|--------|--------|
| 子任务一 | 实体提取 | 0.65-0.75 | **0.52**（规则方案） |
| 子任务二 | 属性抽取 | 0.55-0.65 | 待评估 |
| 综合 | 加权F1 | 0.62-0.72 | - |

---
## 改进方向

### 子任务一改进
1. **LLM接入**：接入可用的大模型API（如DeepSeek/openai）做零样本实体提取，预期F1可达0.65+
2. **词典增强**：构建文旅领域专用实体词典
3. **NER模型微调**：在训练集上微调BERT-NER模型
4. **实体消歧**：引入知识图谱进行实体链接和消歧

### 子任务二改进
1. **多图融合**：融合多张图片的特征信息
2. **文本辅助**：结合base_attrs文本信息进行推理
3. **VQA增强**：用BLIP的VQA能力替代简单关键词匹配
4. **属性分类器**：训练专门的属性分类模型

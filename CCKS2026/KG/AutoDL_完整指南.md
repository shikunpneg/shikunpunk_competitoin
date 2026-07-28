# CCKS B 榜 - AutoDL 云端算力完整方案（70B 以下大模型）

> 本地 RTX 3060 12G 跑 Qwen2.5-3B 都要 30s/条，3B 模型在 relations 任务上 F1 仅 0.087。
> 上 AutoDL 跑 32B / 14B / VL-7B，relations 质量直接上 0.30+。

---

## 1. 选型推荐（70B 以下最稳的组合）

### 1.1 模型选型

| 子任务 | 推荐模型 | 参数量 | 显存需求（FP16） | 用途 |
|--------|---------|-------|----------------|------|
| **任务一**（关系抽取） | **Qwen2.5-32B-Instruct** | 32B | ~64G | 主力 32B，能力远超 3B/7B |
| 备选 | Qwen2.5-14B-Instruct | 14B | ~28G | 速度更快，效果接近 32B |
| 备选 | Qwen2.5-7B-Instruct | 7B | ~14G | 性价比，FP16 单卡 A100 即可 |
| **任务二**（图像） | **Qwen2.5-VL-7B-Instruct** | 7B | ~16G | 真看图，给出 target_attrs |
| 备选 | Qwen2.5-VL-3B-Instruct | 3B | ~8G | 速度翻倍，效果略差 |
| **Embedding** | bge-large-zh-v1.5 | 0.3B | ~1G | 实体消歧/相似度 |

> 70B 以下的"性价比之王"是 **Qwen2.5-32B-Instruct-AWQ (4-bit 量化)**：
> - 4-bit 量化后只需 ~18G 显存，A100 40G 单卡可跑
> - 效果保留 ~95% 原始能力
> - 推理速度 5-8s/条（passage）

### 1.2 GPU 实例选型（AutoDL）

| 方案 | GPU | 显存 | 单价(元/时) | 适合 | 一天(8h)成本 |
|------|-----|-----|-----------|-----|------|
| **A 极简** | 1×A100 | 80G | ~6-8 | 32B FP16 全量 | ~50 |
| **B 推荐** | 1×A100 | 40G | ~3-4 | 32B AWQ / 14B FP16 | ~25 |
| **C 经济** | 1×RTX 4090 | 24G | ~1.5-2 | 7B FP16 / VL-7B | ~12 |
| **D 速度** | 1×H100 | 80G | ~12-15 | 32B FP16, 速度×2 | ~100 |

**最推荐**：
- **任务一**：B 方案 1×A100 40G（跑 32B-AWQ 量化版，~3 元/时，1 轮完整推理 ~2-3 小时）
- **任务二**：C 方案 1×RTX 4090 24G（跑 VL-7B，~2 元/时，202 张图 ~1 小时）

总成本预算：**50-100 元** 即可跑完整套。

---

## 2. 准备：本地操作（3 步）

### 2.1 注册 AutoDL
1. 打开 https://www.autodl.com
2. 注册 + 实名 + 充值（建议先充 100 元）
3. 进入「容器实例」→「租用新实例」

### 2.2 选镜像
- **基础镜像**：`PyTorch 2.1.0 / Python 3.10 / Ubuntu 22.04`
- **可选**：`vLLM 0.6.x` 镜像（如果要用 vLLM 框架）

### 2.3 选 GPU 规格
- 点击「社区镜像」搜 `vllm` 或 `pytorch` 
- 推荐：`vllm/vllm-openai:v0.6.3.post1` （已装好 vLLM + PyTorch + CUDA）
- 区域：选 **A 区**（便宜）或 **B 区**（更稳）

---

## 3. 数据上传：本地 → AutoDL

### 3.1 数据量预估
- train.jsonl (A榜 200条 + B榜 200条): ~1.5 MB
- test_b.jsonl (B榜测试 400条): ~1.5 MB
- dataset.zip (含图片): ~2 GB
- 已有 cache (跑过的中间结果): ~5 MB

### 3.2 上传方式（推荐 jupyter 上传）

```python
# 在 AutoDL 容器内 jupyter 终端执行
mkdir -p /root/ccks
cd /root/ccks

# 方式1: AutoDL 自带的 filebrowser 工具（推荐）
# 容器详情页 → "文件存储" → 上传文件夹

# 方式2: scp（如果开了 ssh）
scp -r E:/ccks/KG/dataset root@<autodl-ip>:/root/ccks/

# 方式3: oss/rsync（更快）
rsync -avz -e ssh E:/ccks/KG/dataset root@<autodl-ip>:/root/ccks/
```

### 3.3 关键文件清单（要带上去）

```
/root/ccks/
├── dataset/                      # 本地的 dataset 文件夹
│   ├── train.jsonl
│   ├── test_a.jsonl
│   ├── test_b.jsonl              # B榜测试集（如有）
│   └── *.csv, *.jsonl             # 已有提交
├── dataset-b/                     # B榜训练集
│   └── dataset/
│       ├── train.jsonl
│       └── test_b.jsonl
├── run_v_*.py                    # 已有脚本
├── run_v_a4_relations.py         # 优化后的 relations 抽取
├── skill/                         # 评分标准
└── models/                        # 本地已下载的模型（可选）
```

> **省事方案**：把整个 E:\ccks\KG 目录打包成 zip 上传（注意不要带 cache/* 和 models/* 这些大文件）

```powershell
# 本地 powershell 执行
Compress-Archive -Path E:\ccks\KG\* -DestinationPath E:\ccks\KG.zip -Force
# 上传到 AutoDL /root/ccks/KG.zip
# 在容器内解压
cd /root/ccks && unzip -q KG.zip -d .
```

---

## 4. 模型下载：AutoDL 容器内

### 4.1 国内镜像加速（关键！）

```bash
# 设置 pip 国内源
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 设置 HuggingFace 国内镜像
export HF_ENDPOINT=https://hf-mirror.com
echo 'export HF_ENDPOINT=https://hf-mirror.com' >> ~/.bashrc

# 设置 ModelScope（备用）
export USE_MODELSCOPE=True
```

### 4.2 下载文本模型（Qwen2.5-32B-AWQ 量化版）

```bash
pip install -U huggingface_hub modelscope

# 方式1: HuggingFace 国内镜像
huggingface-cli download Qwen/Qwen2.5-32B-Instruct-AWQ \
    --local-dir /root/models/Qwen2.5-32B-Instruct-AWQ \
    --resume-download

# 方式2: ModelScope（更稳）
python -c "
from modelscope import snapshot_download
model_dir = snapshot_download(
    'qwen/Qwen2.5-32B-Instruct-AWQ',
    cache_dir='/root/models'
)
print('Downloaded to:', model_dir)
"
```

### 4.3 下载 VL 模型（Qwen2.5-VL-7B-Instruct）

```bash
huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct \
    --local-dir /root/models/Qwen2.5-VL-7B-Instruct \
    --resume-download
```

### 4.4 模型清单（写好 download_all.sh 一次性下载）

```bash
cat > /root/download_all.sh <<'EOF'
#!/bin/bash
set -e
export HF_ENDPOINT=https://hf-mirror.com

echo "=== 1. Qwen2.5-32B-AWQ (任务一) ==="
huggingface-cli download Qwen/Qwen2.5-32B-Instruct-AWQ \
    --local-dir /root/models/Qwen2.5-32B-Instruct-AWQ

echo "=== 2. Qwen2.5-VL-7B (任务二) ==="
huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct \
    --local-dir /root/models/Qwen2.5-VL-7B-Instruct

echo "=== 3. bge-large-zh (embedding) ==="
huggingface-cli download BAAI/bge-large-zh-v1.5 \
    --local-dir /root/models/bge-large-zh-v1.5

echo "All done!"
ls -lah /root/models/
EOF
chmod +x /root/download_all.sh
bash /root/download_all.sh
```

> **模型大小预估**：
> - Qwen2.5-32B-AWQ: ~18G
> - Qwen2.5-VL-7B: ~16G
> - bge-large-zh: ~1.3G
> - **总计约 36G**，按 50MB/s 下载约 12 分钟

---

## 5. 推理框架：vLLM（推荐，比 Ollama 快 3-5 倍）

### 5.1 启动文本模型服务（vLLM 模式）

```bash
# 启动 Qwen2.5-32B-AWQ 服务 (32B 量化版)
python -m vllm.entrypoints.openai.api_server \
    --model /root/models/Qwen2.5-32B-Instruct-AWQ \
    --served-model-name qwen-32b \
    --port 8000 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.9 \
    --dtype float16
```

服务启动后访问 `http://localhost:8000/v1/chat/completions`，与 OpenAI API 完全兼容。

### 5.2 启动 VL 模型服务（另一个端口）

```bash
# 启动 Qwen2.5-VL-7B 服务 (端口 8001)
python -m vllm.entrypoints.openai.api_server \
    --model /root/models/Qwen2.5-VL-7B-Instruct \
    --served-model-name qwen-vl-7b \
    --port 8001 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.9 \
    --allowed-local-media-path / \
    --dtype float16
```

### 5.3 检查服务

```bash
# 文本服务
curl http://localhost:8000/v1/models

# VL 服务
curl http://localhost:8001/v1/models
```

---

## 6. 运行脚本（直接复用本地脚本，远程调用 vLLM）

> 本地所有 run_v_*.py 只需把 `ollama_call` 改成 `vllm_call` 即可。
> 修改一处，全套脚本生效。

### 6.1 通用 vllm_call 工具（保存为 `vllm_utils.py`）

```python
"""vLLM OpenAI-compatible API 调用工具"""
import requests
import base64
import re
import json

VLLM_TEXT = "http://localhost:8000/v1/chat/completions"
VLLM_VL = "http://localhost:8001/v1/chat/completions"


def vllm_text(prompt, model="qwen-32b", temperature=0.1, max_tokens=2500, timeout=120):
    """调用文本模型 (任务一)"""
    try:
        r = requests.post(VLLM_TEXT,
                          json={"model": model,
                                "messages": [{"role": "user", "content": prompt}],
                                "temperature": temperature,
                                "max_tokens": max_tokens},
                          timeout=timeout)
        return r.json()['choices'][0]['message']['content']
    except Exception as e:
        print(f"[vllm_text err: {e}]")
        return ""


def vllm_vl(prompt, image_path, model="qwen-vl-7b", temperature=0.1, max_tokens=2000, timeout=180):
    """调用视觉模型 (任务二)"""
    with open(image_path, 'rb') as f:
        img_b64 = base64.b64encode(f.read()).decode()
    try:
        r = requests.post(VLLM_VL,
                          json={"model": model,
                                "messages": [{
                                    "role": "user",
                                    "content": [
                                        {"type": "image_url",
                                         "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                                        {"type": "text", "text": prompt}
                                    ]
                                }],
                                "temperature": temperature,
                                "max_tokens": max_tokens},
                          timeout=timeout)
        return r.json()['choices'][0]['message']['content']
    except Exception as e:
        print(f"[vllm_vl err: {e}]")
        return ""


def parse_json_strict(text):
    """从 LLM 输出中提取最外层 JSON 对象"""
    if not text:
        return {}
    text = re.sub(r'^```(?:json)?\s*', '', text.strip(), flags=re.MULTILINE)
    text = re.sub(r'\s*```\s*$', '', text, flags=re.MULTILINE)
    m = re.search(r'\{[\s\S]*\}', text)
    if m:
        try:
            return json.loads(m.group())
        except:
            return {}
    return {}
```

### 6.2 任务一：vLLM 32B 跑 relations（核心提速点）

> 任务一占 60% 分，关系抽取从 0.087 → 期望 0.35+。

```python
# run_v_a4_vllm.py  (基于本地 run_v_a4_relations.py 改)
# 主要改动: ollama_call → vllm_text

import sys
sys.path.insert(0, '/root/ccks')
from vllm_utils import vllm_text, parse_json_strict

# 把原脚本中的 ollama_call 替换为:
def ollama_call(prompt, timeout=120):
    return vllm_text(prompt, model="qwen-32b", temperature=0.1, max_tokens=2500, timeout=timeout)

# 其余逻辑 (few-shot, parse, 5-fold eval) 完全不变
# 参考本地: run_v_a4_relations.py
```

### 6.3 任务二：vLLM VL-7B 跑图像

```python
# run_v_a4_vl.py
import sys, os, json
sys.path.insert(0, '/root/ccks')
from vllm_utils import vllm_vl, parse_json_strict

# 加载 B榜测试集
test_b = []
with open('/root/ccks/dataset-b/dataset/test_b.jsonl', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        if d:
            test_b.append(d)

t_test = [d for d in test_b if 'media_paths' in d]
print(f"任务二样本: {len(t_test)}")

# few-shot 例子 (从 A榜训练集挑 3 个 type)
fewshot = """
[示例1] (architectural_spot)
图片是一座徽派古建筑，白墙黛瓦马头墙。
输出: {"architectural_type": {"type_name": "古建筑", "sub_type": "徽派建筑"},
       "visual_features": [{"visual_elements": "墙体", "specific_feature": "白墙黛瓦"}]}

[示例2] (artifacts)
图片是一只青花瓷瓶，蓝白相间。
输出: {"artifact_type": "瓷器", "visual_features": [...], "pattern": "青花"}

[示例3] (landscape)
图片是桂林山水，喀斯特地貌。
输出: {"landscape_type": "山水", "geological_feature": "喀斯特地貌"}
"""

results = []
for i, s in enumerate(t_test):
    img_path = '/root/ccks/dataset-b/' + s['media_paths'][0]  # 假设 path 是相对路径
    entity_type = s.get('type', 'unknown')
    prompt = f"""你是视觉理解专家. 根据图片提取文旅领域结构化属性.

## Few-shot 示例
{fewshot}

## 现在请处理
实体类型: {entity_type}
图片: <attached>

输出 JSON:"""

    resp = vllm_vl(prompt, img_path, model="qwen-vl-7b")
    attrs = parse_json_strict(resp)
    results.append({'id': s['id'], 'entities': [], 'relations': [], 'target_attrs': attrs})
    if (i+1) % 10 == 0:
        print(f"  [{i+1}/{len(t_test)}] {s['id']}: {len(attrs)} keys")

# 写文件
with open('/root/ccks/dataset-b/dataset/submit_v_a4_vl.jsonl', 'w', encoding='utf-8') as f:
    for r in results:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print("Done!")
```

### 6.4 合并两个任务 → 最终提交

```python
# run_v_a4_merge.py
import json, csv

t1 = {}
with open('/root/ccks/dataset-b/dataset/submit_v_a4_text.jsonl', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        t1[r['id']] = r

t2 = {}
with open('/root/ccks/dataset-b/dataset/submit_v_a4_vl.jsonl', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        t2[r['id']] = r

# 加载测试集确定顺序
test_b = []
with open('/root/ccks/dataset-b/dataset/test_b.jsonl', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        if d:
            test_b.append(d['id'])

all_results = []
for sid in test_b:
    r = t1.get(sid) or t2.get(sid) or {'id': sid, 'entities': [], 'relations': [], 'target_attrs': {}}
    all_results.append(r)

# 写 csv + jsonl
with open('/root/ccks/dataset-b/dataset/submit_v_a4.jsonl', 'w', encoding='utf-8') as f:
    for r in all_results:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

with open('/root/ccks/dataset-b/dataset/submit_v_a4.csv', 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f, quoting=csv.QUOTE_ALL)
    w.writerow(['id', 'entities', 'relations', 'target_attrs'])
    for r in all_results:
        w.writerow([r['id'],
                    json.dumps(r['entities'], ensure_ascii=False),
                    json.dumps(r['relations'], ensure_ascii=False),
                    json.dumps(r['target_attrs'], ensure_ascii=False)])
print(f"v_a4 提交: {len(all_results)} 条")
```

---

## 7. 完整运行流程（一步步照做）

### 7.1 在 AutoDL 容器内

```bash
# === 步骤1: 上传数据（已通过 jupyter filebrowser 传好）===
ls /root/ccks/   # 确认 dataset, dataset-b, run_v_*.py 都在

# === 步骤2: 下载模型（一次性，约 12 分钟）===
cd /root
export HF_ENDPOINT=https://hf-mirror.com
bash download_all.sh

# === 步骤3: 安装依赖 ===
pip install vllm==0.6.3.post1 modelscope huggingface_hub jieba

# === 步骤4: 启动 vLLM 服务（任务一 + 任务二）===
# 终端 A: 32B 文本服务
python -m vllm.entrypoints.openai.api_server \
    --model /root/models/Qwen2.5-32B-Instruct-AWQ \
    --served-model-name qwen-32b --port 8000 \
    --max-model-len 4096 --gpu-memory-utilization 0.9

# 终端 B: VL 服务
python -m vllm.entrypoints.openai.api_server \
    --model /root/models/Qwen2.5-VL-7B-Instruct \
    --served-model-name qwen-vl-7b --port 8001 \
    --max-model-len 4096 --gpu-memory-utilization 0.9 \
    --allowed-local-media-path /

# === 步骤5: 任务一 5-fold 评估 (5-10 分钟) ===
cd /root/ccks
python run_v_a4_vllm.py 2>&1 | tee run_log_a4_vllm.txt

# === 步骤6: 任务一 完整推理 (10-15 分钟) ===
python run_v_a4_full_vllm.py 2>&1 | tee run_log_a4_full.txt

# === 步骤7: 任务二 推理 (1-2 小时) ===
python run_v_a4_vl.py 2>&1 | tee run_log_a4_vl.txt

# === 步骤8: 合并 + 写文件 ===
python run_v_a4_merge.py
```

### 7.2 结果下载回本地

```bash
# 在容器内打包提交文件
cd /root/ccks/dataset-b/dataset
zip submit_v_a4.zip submit_v_a4.csv submit_v_a4.jsonl

# jupyter filebrowser 下载到本地 E:\ccks\KG\dataset-b\dataset\
```

---

## 8. 成本与时间估算

| 阶段 | 时长 | 单价 | 小计 |
|------|------|------|------|
| 模型下载 | 15 min | 3 元/时 | 0.75 元 |
| 5-fold 评估 (调试) | 15 min | 3 元/时 | 0.75 元 |
| 任务一 完整推理 (200条) | 15 min | 3 元/时 | 0.75 元 |
| 任务二 完整推理 (202图) | 60 min | 2 元/时 | 2 元 |
| 合并 + 验证 | 5 min | 3 元/时 | 0.25 元 |
| **总计** | **~2h** | — | **~5 元** |

> **特别提醒**：AutoDL 按秒计费，用完一定点「关机」而不是「销毁」。
> 关机后数据保留 30 天，再次开机秒级恢复。

---

## 9. 避坑清单

1. **必须设 HF_ENDPOINT**：AutoDL 容器内能直连 HuggingFace，但走 hf-mirror.com 更快。
2. **端口 8000/8001 不要冲突**：用 jupyter 启动 vLLM，不要在主终端跑。
3. **AWQ 量化版要求 vLLM ≥ 0.4**：AutoDL 镜像选 v0.6+。
4. **VL 模型需要 `--allowed-local-media-path /`**：否则 base64 图片会被拒。
5. **图片相对路径**：上传前确认 dataset-b 中 media_paths 是相对路径还是绝对路径。
6. **checkpoint 缓存**：每跑 50 条保存一次 cache/，避免断线丢失。
7. **不要用 jupyter terminal 跑长任务**：用 nohup + 后台。

```bash
# 后台启动 + 日志
nohup python run_v_a4_full_vllm.py > run.log 2>&1 &
echo $! > run.pid
# 查看进度
tail -f run.log
```

---

## 10. 进阶：70B 方案（预算够时）

如果想再上一档，用 **Qwen2.5-72B-Instruct-AWQ**（4-bit 量化后 ~40G）：

```bash
huggingface-cli download Qwen/Qwen2.5-72B-Instruct-AWQ \
    --local-dir /root/models/Qwen2.5-72B-Instruct-AWQ

python -m vllm.entrypoints.openai.api_server \
    --model /root/models/Qwen2.5-72B-Instruct-AWQ \
    --served-model-name qwen-72b --port 8000 \
    --max-model-len 4096 --gpu-memory-utilization 0.9
```

> 70B+ 72B 速度约 8-12s/条（passage），但效果比 32B 再上一档。
> 需要 1×H100 80G 或 1×A100 80G，预算翻倍。

---

## 11. 一键启动脚本

完整版 `start_all.sh`：

```bash
#!/bin/bash
set -e
cd /root/ccks

# 1. 后台启动 32B 文本服务
nohup python -m vllm.entrypoints.openai.api_server \
    --model /root/models/Qwen2.5-32B-Instruct-AWQ \
    --served-model-name qwen-32b --port 8000 \
    --max-model-len 4096 --gpu-memory-utilization 0.9 \
    > /root/vllm_32b.log 2>&1 &
echo $! > /root/vllm_32b.pid

# 2. 后台启动 VL 服务
nohup python -m vllm.entrypoints.openai.api_server \
    --model /root/models/Qwen2.5-VL-7B-Instruct \
    --served-model-name qwen-vl-7b --port 8001 \
    --max-model-len 4096 --gpu-memory-utilization 0.9 \
    --allowed-local-media-path / \
    > /root/vllm_vl.log 2>&1 &
echo $! > /root/vllm_vl.pid

# 3. 等服务起来 (健康检查)
echo "等待 vLLM 服务启动..."
for i in {1..60}; do
    if curl -s http://localhost:8000/v1/models > /dev/null 2>&1 \
       && curl -s http://localhost:8001/v1/models > /dev/null 2>&1; then
        echo "服务已就绪 (i=$i)"
        break
    fi
    sleep 10
done

# 4. 跑任务一 + 任务二
echo "=== 任务一 5-fold 评估 ==="
python run_v_a4_vllm.py 2>&1 | tee run_log_a4_vllm.txt

echo "=== 任务一 完整推理 ==="
python run_v_a4_full_vllm.py 2>&1 | tee run_log_a4_full.txt

echo "=== 任务二 推理 ==="
python run_v_a4_vl.py 2>&1 | tee run_log_a4_vl.txt

echo "=== 合并 ==="
python run_v_a4_merge.py

echo "=== 全部完成 ==="
ls -la /root/ccks/dataset-b/dataset/submit_v_a4.*
```

---

## 12. 答疑

**Q1: AutoDL 容器内能访问外网吗？**
A: 默认可以。pip / apt / huggingface 直连都 OK，hf-mirror.com 是加速。

**Q2: 数据上传慢怎么办？**
A: 用 AutoDL 的「文件存储」功能，先传到 AutoDL 的 OSS，再在容器内 wget，比直传快 5-10 倍。

**Q3: 跑一半容器被回收？**
A: 不会，AutoDL 容器在你主动关机前一直运行。建议每 50 条 cache 一次。

**Q4: 可以中途换 GPU 吗？**
A: 可以，先关机 → 选新规格 → 重启（数据保留）。

**Q5: 模型权重要不要 git lfs？**
A: 用 huggingface-cli 或 modelscope 直接下，不要 git clone（太慢）。

---

## 附录：完整命令清单（可复制粘贴）

```bash
# === 1. 环境准备 ===
export HF_ENDPOINT=https://hf-mirror.com
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
pip install vllm modelscope huggingface_hub jieba scikit-learn torchcrf transformers

# === 2. 模型下载 ===
huggingface-cli download Qwen/Qwen2.5-32B-Instruct-AWQ --local-dir /root/models/Qwen2.5-32B-Instruct-AWQ
huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct --local-dir /root/models/Qwen2.5-VL-7B-Instruct
huggingface-cli download BAAI/bge-large-zh-v1.5 --local-dir /root/models/bge-large-zh-v1.5

# === 3. 启动服务 ===
nohup python -m vllm.entrypoints.openai.api_server --model /root/models/Qwen2.5-32B-Instruct-AWQ --served-model-name qwen-32b --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.9 > /root/vllm_32b.log 2>&1 &
nohup python -m vllm.entrypoints.openai.api_server --model /root/models/Qwen2.5-VL-7B-Instruct --served-model-name qwen-vl-7b --port 8001 --max-model-len 4096 --gpu-memory-utilization 0.9 --allowed-local-media-path / > /root/vllm_vl.log 2>&1 &

# === 4. 验证服务 ===
curl http://localhost:8000/v1/models
curl http://localhost:8001/v1/models

# === 5. 跑任务 ===
cd /root/ccks
python run_v_a4_full_vllm.py  # 任务一 (200 passage)
python run_v_a4_vl.py          # 任务二 (202 image)
python run_v_a4_merge.py       # 合并

# === 6. 下载结果 ===
# jupyter filebrowser 下载 submit_v_a4.csv / submit_v_a4.jsonl
```

---

**方案核心一句话**：AutoDL A100 40G + Qwen2.5-32B-AWQ + Qwen2.5-VL-7B，50 元搞定 60% 任务一的分数提升。

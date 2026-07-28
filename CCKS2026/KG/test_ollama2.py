"""测试Ollama qwen2.5:3b的实体提取能力"""
import requests
import json
import time

# 实际样本测试
test_passage = "南宋绍兴年间（1136年），岳飞在郾城大破金军，取得郾城大捷。这场战役的胜利，奠定了宋金对峙的局面。"

# Prompt: 实体提取
prompt = f"""你是文旅领域知识图谱构建专家。请从以下文本中提取所有细粒度有效实体（如具体人名、地名、事件名、作品名等），过滤语义宽泛的泛化词（如"文学家"、"历史人物"、"传统美食"等）。

要求：
1. 提取具有实际信息价值的领域特定实体
2. 同一实体的不同表述规范化为同一名称
3. 只输出实体列表，不要解释

文本：{test_passage}

请以严格的JSON格式输出，格式：{{"entities": ["实体1", "实体2", ...]}}"""

t0 = time.time()
r = requests.post(
    'http://localhost:11434/api/generate',
    json={
        'model': 'qwen2.5:3b',
        'prompt': prompt,
        'stream': False,
        'options': {'temperature': 0.1, 'num_predict': 512}
    },
    timeout=120
)
t1 = time.time()
print(f'Status: {r.status_code}, Time: {t1-t0:.2f}s')
data = r.json()
print('Response:')
print(data.get('response', ''))
print('\n---')
print('Eval count:', data.get('eval_count'))

import requests
import json

# 测试Ollama qwen2.5:3b
r = requests.post(
    'http://localhost:11434/api/generate',
    json={
        'model': 'qwen2.5:3b',
        'prompt': '请用JSON格式输出: {"hello":"world"}',
        'stream': False
    },
    timeout=120
)
print('Status:', r.status_code)
print('Response:')
data = r.json()
print(data.get('response', '')[:500])
print('\n---')
print('Eval count:', data.get('eval_count'))
print('Duration:', data.get('total_duration', 0) / 1e9, 's')

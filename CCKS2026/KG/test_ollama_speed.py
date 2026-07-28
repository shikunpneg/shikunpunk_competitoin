"""Ollama 性能测试"""
import requests, time

print('=== Warmup ===', flush=True)
t0 = time.time()
r = requests.post('http://localhost:11434/api/generate', json={
    'model': 'qwen2.5:7b',
    'prompt': 'hi',
    'stream': False,
    'options': {'num_predict': 3, 'num_ctx': 2048}
}, timeout=120)
print(f'Warmup: {r.elapsed.total_seconds():.1f}s, status={r.status_code}', flush=True)

print('\n=== Real test (100 tokens) ===', flush=True)
t0 = time.time()
r = requests.post('http://localhost:11434/api/generate', json={
    'model': 'qwen2.5:7b',
    'prompt': '从下列中文文本中抽取实体和关系, 输出JSON. 文本: 豫园是上海现存江南明清风格古典园林之一。',
    'stream': False,
    'options': {'num_predict': 200, 'num_ctx': 2048}
}, timeout=180)
print(f'Time: {time.time()-t0:.1f}s, resp len: {len(r.text)}', flush=True)
print('Response:', r.json().get('response','')[:500], flush=True)

print('\n=== Real test (1000 tokens) ===', flush=True)
t0 = time.time()
r = requests.post('http://localhost:11434/api/generate', json={
    'model': 'qwen2.5:7b',
    'prompt': '从下列中文文本中抽取实体和关系, 输出JSON格式: {"entities": [], "relations": []}. 文本: 豫园是上海现存江南明清风格古典园林之一。',
    'stream': False,
    'options': {'num_predict': 1000, 'num_ctx': 4096}
}, timeout=300)
print(f'Time: {time.time()-t0:.1f}s, resp len: {len(r.text)}', flush=True)

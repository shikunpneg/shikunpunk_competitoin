"""测试moondream英文prompt效果"""
import requests, time, base64

img_url = "https://ccks-tianchi.shuwen.com/images/t2_042.png"
resp = requests.get(img_url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
img_b64 = base64.b64encode(resp.content).decode('utf-8')

# 用英文prompt，要求输出中文但让它先理解
prompt = """Look at this image carefully. It is a Chinese cultural artifact.
1. What type of artifact is it? (e.g., ceramic, bronze, jade, painting, sculpture)
2. What is the sub-type?
3. List 5-7 specific visual features you can see (e.g., color, shape, decoration, material, pattern)

Output in this exact JSON format:
{
  "artifacts_type": {"type_name": "...", "sub_type": "..."},
  "visual_features": [
    {"visual_elements": "category", "specific_feature": "actual feature"},
    ...
  ]
}"""

t0 = time.time()
r = requests.post(
    'http://localhost:11434/api/generate',
    json={
        'model': 'moondream',
        'prompt': prompt,
        'images': [img_b64],
        'stream': False,
        'options': {'temperature': 0.1, 'num_predict': 1000}
    },
    timeout=180
)
print('Time:', round(time.time()-t0, 1), 's')
print('Response:')
print(r.json().get('response', ''))

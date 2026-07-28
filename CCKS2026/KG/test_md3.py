"""测试moondream简短中文prompt"""
import requests, time, base64

img_url = "https://ccks-tianchi.shuwen.com/images/t2_042.png"
resp = requests.get(img_url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
img_b64 = base64.b64encode(resp.content).decode('utf-8')

# 简短prompt
prompts_to_try = [
    "用中文描述这张图片中的文物类型。",
    "这张图片是什么文物？用中文回答。",
    "What's in this image?",
    "Describe this image in detail."
]

for prompt in prompts_to_try:
    print('=== Prompt:', prompt)
    t0 = time.time()
    r = requests.post(
        'http://localhost:11434/api/generate',
        json={
            'model': 'moondream',
            'prompt': prompt,
            'images': [img_b64],
            'stream': False,
            'options': {'temperature': 0.1, 'num_predict': 500}
        },
        timeout=60
    )
    print('Time:', round(time.time()-t0, 1), 's')
    print('Response:', r.json().get('response', ''))
    print()

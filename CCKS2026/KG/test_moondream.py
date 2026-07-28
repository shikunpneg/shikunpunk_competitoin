"""测试moondream看图能力"""
import requests, time
import base64

# 下载一张测试图片
img_url = "https://ccks-tianchi.shuwen.com/images/t2_042.png"
resp = requests.get(img_url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
print('Image size:', len(resp.content), 'bytes')
if resp.status_code == 200:
    img_b64 = base64.b64encode(resp.content).decode('utf-8')
else:
    print('Failed:', resp.status_code)
    exit()

prompt = "请仔细观察图片，描述图片中的内容（如：建筑类型、风格、视觉特征等），用中文回答。"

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
    timeout=120
)
print('Time:', round(time.time()-t0, 1), 's')
print('Response:')
print(r.json().get('response', ''))

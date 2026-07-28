"""调试：看moondream真实输出"""
import requests, time, base64, re, json

img_url = "https://ccks-tianchi.shuwen.com/images/t1_001.png"
resp = requests.get(img_url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
print('Image size:', len(resp.content))
if resp.status_code != 200:
    print('Failed:', resp.status_code, resp.text[:100])
    exit()
img_b64 = base64.b64encode(resp.content).decode('utf-8')

# 不同prompt测试
prompts = [
    # 1. 完全中文,严格要求JSON
    """请仔细观察这张中国建筑图片。输出严格的JSON：
{
  "architectural_type": {"type_name": "中文类型", "sub_type": "中文子类型"},
  "architectural_style": {"style_name": "中文风格", "sub_style": "中文子风格"},
  "visual_features": [{"visual_elements": "类别", "specific_feature": "特征"}]
}
要求：至少5条visual_features；用中文；只输出JSON不要其他文字。""",

    # 2. 英文简单
    "Describe this Chinese building briefly.",
]

for i, prompt in enumerate(prompts):
    print(f'=== Prompt {i+1} ===')
    t0 = time.time()
    r = requests.post(
        'http://localhost:11434/api/generate',
        json={
            'model': 'moondream',
            'prompt': prompt,
            'images': [img_b64],
            'stream': False,
            'options': {'temperature': 0.1, 'num_predict': 1500}
        },
        timeout=60
    )
    print('Time:', round(time.time()-t0, 1), 's')
    print('Response:', repr(r.json().get('response', ''))[:500])
    print()

"""测试改进的moondream prompt"""
import requests, time, base64

img_url = "https://ccks-tianchi.shuwen.com/images/t2_042.png"
resp = requests.get(img_url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
img_b64 = base64.b64encode(resp.content).decode('utf-8')

# 强化prompt: 要求中文+严格JSON
prompt = """请仔细观察这张中国文物图片。按以下严格的JSON格式输出（不要任何其他说明文字，只输出JSON）：

{
  "artifacts_type": {
    "type_name": "文物类型(中文，如:陶瓷器、金属器、玉石器、书画、雕塑)",
    "sub_type": "具体子类型(中文，如:唐三彩、青花瓷、金银器)"
  },
  "visual_features": [
    {"visual_elements": "视觉类别(中文，如:颜色、形状、装饰、材质、纹饰)", "specific_feature": "具体特征(中文，5-15字)"},
    ...至少5条
  ]
}

注意：
1. 必须用中文输出
2. JSON格式必须严格正确
3. 不知道的字段填空字符串
4. visual_features至少5-7条
5. 只输出JSON，不要markdown代码块"""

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
    timeout=180
)
print('Time:', round(time.time()-t0, 1), 's')
print('Response:')
resp_text = r.json().get('response', '')
print(resp_text)

# 尝试解析
import json, re
try:
    data = json.loads(resp_text)
    print('\n解析成功:', json.dumps(data, ensure_ascii=False, indent=2)[:500])
except:
    json_match = re.search(r'\{.*\}', resp_text, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group())
            print('\n宽松解析成功:', json.dumps(data, ensure_ascii=False, indent=2)[:500])
        except Exception as e:
            print('JSON解析失败:', e)

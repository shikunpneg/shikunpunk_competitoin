"""测试Ollama qwen2.5:7b做子任务二的速度和质量"""
import requests, time, json

url = 'http://localhost:11434/api/generate'

prompt = """你是中国文旅知识图谱专家。请根据图片的类型，生成符合schema的target_attrs JSON。

【训练集示例 - artifacts】
{"artifacts_type": {"type_name": "陶瓷器", "sub_type": "青花瓷"}, "visual_features": [{"visual_elements": "颜色主调", "specific_feature": "青花蓝"}, {"visual_elements": "纹饰主题", "specific_feature": "缠枝莲"}, {"visual_elements": "表面工艺", "specific_feature": "釉下彩"}, {"visual_elements": "造型轮廓", "specific_feature": "圆形"}, {"visual_elements": "材质质感", "specific_feature": "瓷光"}]}

【训练集示例 - architectural_spot】
{"architectural_type": {"type_name": "园林建筑", "sub_type": "皇家园林"}, "architectural_style": {"style_name": "江南园林", "sub_style": "皇家气派"}, "visual_features": [{"visual_elements": "屋顶形式", "specific_feature": "歇山顶"}, {"visual_elements": "装饰元素", "specific_feature": "彩画"}]}

【训练集示例 - landscape】
{"landscape_type": {"type_name": "地质奇观", "sub_type": "溶洞景区"}, "landscape_style": [{"style_name": "地貌成因", "sub_style": "喀斯特地貌"}], "visual_features": [{"visual_elements": "主色调", "specific_feature": "黄褐色系"}, {"visual_elements": "空间层次", "specific_feature": "幽深"}]}

现在请为类型=artifacts 的图片生成target_attrs（不要任何解释文字，只输出JSON）："""

t0 = time.time()
r = requests.post(url, json={
    'model': 'qwen2.5:7b',
    'prompt': prompt,
    'stream': False,
    'options': {'temperature': 0.2, 'num_predict': 800}
}, timeout=120)
elapsed = time.time() - t0
print('耗时:', round(elapsed, 1), '秒')
print('响应:')
print(r.json().get('response', ''))

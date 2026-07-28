"""快速测试prompt效果"""
import requests, time, json, re

passage = "九一八事变后，日军侵占东北三省。1935年12月9日，在中国共产党的领导下，北平（今北京）市大中学校爱国学生组织发动大规模的抗日爱国运动，即一二九运动。"

prompt = """你是文旅领域知识图谱构建专家。请从文本中提取所有细粒度有效实体（人名、地名、事件名、文物名、作品名、时间、机构等具体实体），过滤泛化词（历史人物、文学作品、传统美食等无具体指代的词），并抽取实体间的语义关系。

【示例】
文本：徐州伏羊食俗是徐州地区流传的饮食习俗。据地方志载，最早吃伏羊叫"尝新节"，又叫"姑姑节"。
输出：{"entities": ["徐州伏羊食俗", "徐州", "尝新节", "姑姑节"], "relations": [{"subject": "徐州伏羊食俗", "description": "流传于徐州地区", "object": "徐州"}]}

【待处理文本】
""" + passage + """

请严格按以下JSON格式输出（不要任何解释文字）：
{"entities": ["实体1", "实体2", ...], "relations": [{"subject": "实体1", "description": "关系描述", "object": "实体2"}, ...]}

要求：
1. entities必须真实出现在文本中
2. 最多输出20个实体和15个关系"""

t0 = time.time()
r = requests.post(
    'http://localhost:11434/api/generate',
    json={'model': 'qwen2.5:3b', 'prompt': prompt, 'stream': False,
          'options': {'temperature': 0.1, 'num_predict': 1500}},
    timeout=120
)
print('Time:', time.time() - t0, 's')
resp = r.json().get('response', '')
print('Response:')
print(resp)
print('---')
print('Eval count:', r.json().get('eval_count'))

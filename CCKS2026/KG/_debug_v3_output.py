"""诊断 v3 输出问题 - 不杀进程"""
import paramiko

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# 先看 log 中的原始输出
cmd = """
cd /root/autodl-tmp/ccks && /root/miniconda3/bin/python3 -c "
import json
# 看看 check_point 的最新内容
try:
    with open('output/llm_checkpoint.jsonl') as f:
        lines = f.readlines()
    print(f'Checkpoint: {len(lines)} 条')
    if lines:
        d = json.loads(lines[0])
        print(f'ID: {d[\"id\"]}')
        print(f'实体({len(d[\"entities\"])}): {d[\"entities\"][:20]}')
        print(f'关系({len(d[\"relations\"])}):')
        for r in d['relations'][:10]:
            print(f'  {r[\"subject\"]} --{r[\"description\"]}--> {r[\"object\"]}')
except:
    print('No checkpoint yet')
"
"""
stdin, stdout, stderr = client.exec_command(cmd, timeout=15)
print("=== 检查点数据 ===")
print(stdout.read().decode('utf-8', errors='replace'))
print(stderr.read().decode('utf-8', errors='replace')[:500])

# 再来个更彻底的诊断：打印第一段的原始输出
cmd2 = r"""
cd /root/autodl-tmp/ccks && /root/miniconda3/bin/python3 -c "
import json
from transformers import AutoTokenizer
import re

model_path = '/root/autodl-tmp/models/qwen/Qwen2.5-7B-Instruct/'
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

with open('dataset/test_b.jsonl') as f:
    d = json.loads(f.readline())

passage = d['passage'][:500]
print(f'=== Passage ({len(passage)}字) ===')
print(passage)
print()

# 模拟 extract_json 看能解析出什么
PROMPT_TPL = open('run_passage_llm.py', encoding='utf-8').read()
# 直接提取 prompt 部分
import ast
# 简单点：手动模拟 prompt
prompt_sample = '''你是文旅知识图谱构建专家。按以下步骤从段落中提取实体和关系，严格按JSON格式输出。\
【第一步：句法分析】...【第二步：实体提取】...【输出要求】只输出单个JSON对象。\
段落：''' + passage

messages = [{'role': 'user', 'content': prompt_sample}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print(f'=== 完整 prompt token 数 ===')
tokens = tokenizer(text, return_tensors='pt')
print(f'input_ids: {tokens[\"input_ids\"].shape[1]}')
"
"""
stdin, stdout, stderr = client.exec_command(cmd2, timeout=30)
print("\n=== prompt 诊断 ===")
print(stdout.read().decode('utf-8', errors='replace')[:2000])
err_out = stderr.read().decode('utf-8', errors='replace')
if err_out.strip():
    print(f"[ERR] {err_out[:500]}")

client.close()

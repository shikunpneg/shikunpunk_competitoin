"""诊断 Qwen2.5 聊天模板输出"""
import paramiko

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# Kill current run
client.exec_command("pkill -f run_passage_llm 2>/dev/null", timeout=5)

import time; time.sleep(1)

# Test: print what the chat template actually produces
test_code = r'''
import json
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("/root/autodl-tmp/models/qwen/Qwen2.5-7B-Instruct/", trust_remote_code=True)

# Case 1: System + User
messages1 = [
    {"role": "system", "content": "你是一位专家。只输出JSON。"},
    {"role": "user", "content": "从段落中提取实体。段落：宏村是徽派建筑。"},
]
text1 = tokenizer.apply_chat_template(messages1, tokenize=False, add_generation_prompt=True)
print("=== System + User ===")
print(text1)
print()

# Case 2: User only
messages2 = [
    {"role": "user", "content": "你是一位专家。从段落中提取实体。只输出JSON。\n\n段落：宏村是徽派建筑。\n\n输出格式：{\"entities\": []}"},
]
text2 = tokenizer.apply_chat_template(messages2, tokenize=False, add_generation_prompt=True)
print("=== User only ===")
print(text2)
print()

# Case 3: Show tokenizer.chat_template
print("=== Chat Template ===")
print(tokenizer.chat_template[:500] if tokenizer.chat_template else "None")
'''

stdin, stdout, stderr = client.exec_command(
    f"cd /root/autodl-tmp/ccks && /root/miniconda3/bin/python3 -c '{test_code}' 2>&1",
    timeout=30
)
out = stdout.read().decode('utf-8', errors='replace')
err = stderr.read().decode('utf-8', errors='replace')
print(out[:3000])
if err:
    print(f"[ERR] {err[:500]}")

client.close()

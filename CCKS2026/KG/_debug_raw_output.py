"""检查模型的原始输出"""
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

import time
time.sleep(2)

# Quick test to see raw model output
TEST_SCRIPT = """
import json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "/root/autodl-tmp/models/qwen/Qwen2.5-7B-Instruct/"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)

passage = "宏村位于安徽省黄山市黟县，是徽派建筑的代表，被誉为'画中的村庄'。村中保存完好的明清古建筑有137栋，其中承志堂最为著名。月沼是宏村的中心水景，四周环绕着古建筑群。"
prompt = "你是一位文旅领域实体关系抽取专家。请从以下段落中提取所有实体及它们之间的关系。\\n\\n段落：\\n" + passage + "\\n\\n要求：\\n1. 实体必须是段落中出现的具体名词\\n2. 尽可能提取所有实体\\n3. 关系是实体之间的语义关联\\n4. 只输出JSON格式\\n\\n{\\\"entities\\\": [\\\"实体1\\\"], \\\"relations\\\": [{\\\"subject\\\": \\\"实体1\\\", \\\"description\\\": \\\"关系描述\\\", \\\"object\\\": \\\"实体2\\\"}]}"

messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print("PROMPT:", text[:500])

inputs = tokenizer(text, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512, do_sample=False)
response = outputs[0][inputs['input_ids'].shape[1]:]
result = tokenizer.decode(response, skip_special_tokens=True)
print("RESULT:", result)
print("---")
print("RAW BYTES:", repr(result[:500]))
"""

# Write test script
stdin, stdout, stderr = client.exec_command(f"cat > /root/autodl-tmp/ccks/test_raw_output.py << 'PYEOF'\n{TEST_SCRIPT}\nPYEOF", timeout=10)
print("Write:", stderr.read().decode())

# Run
stdin, stdout, stderr = client.exec_command(f"cd /root/autodl-tmp/ccks && /root/miniconda3/bin/python3 test_raw_output.py 2>&1", timeout=120)
out = stdout.read().decode('utf-8', errors='replace')
err = stderr.read().decode('utf-8', errors='replace')

print("=== RAW OUTPUT ===")
print(out)
if err:
    print("=== STDERR ===")
    print(err[:500])

client.close()

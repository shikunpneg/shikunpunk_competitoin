"""上传 passage LLM 脚本到 AutoDL"""
import paramiko
import os

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"
LOCAL_SCRIPT = r"E:\ccks\KG\_run_passage_llm.py"
REMOTE_PATH = "/root/autodl-tmp/ccks/run_passage_llm.py"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# SFTP upload
sftp = client.open_sftp()
sftp.put(LOCAL_SCRIPT, REMOTE_PATH)
sftp.close()

# Verify + set executable
stdin, stdout, stderr = client.exec_command(f"ls -la {REMOTE_PATH}; wc -l {REMOTE_PATH}", timeout=10)
print(stdout.read().decode('utf-8', errors='replace'))

print("Upload successful!")

# Check if transformers is compatible
stdin, stdout, stderr = client.exec_command(
    'python3 -c "from transformers import AutoModelForCausalLM, AutoTokenizer; print(\'OK\')"',
    timeout=15
)
out = stdout.read().decode('utf-8', errors='replace').strip()
err = stderr.read().decode('utf-8', errors='replace').strip()
print(f"Transformers check: {out}")
if err:
    print(f"  [ERR] {err[:500]}")

# Check model exists
stdin, stdout, stderr = client.exec_command(
    "ls /root/autodl-tmp/models/qwen/Qwen2.5-7B-Instruct/config.json 2>/dev/null && echo 'Model OK' || echo 'Model not found'",
    timeout=10
)
print(stdout.read().decode().strip())

client.close()

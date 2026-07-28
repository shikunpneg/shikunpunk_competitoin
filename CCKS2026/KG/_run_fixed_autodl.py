"""上传修复版并启动，同时写评分函数"""
import paramiko
import time

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"
LOCAL = r"E:\ccks\KG\_run_passage_llm.py"
REMOTE = "/root/autodl-tmp/ccks/run_passage_llm.py"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# Kill previous runs
client.exec_command("pkill -f run_passage_llm 2>/dev/null", timeout=5)
time.sleep(1)

# Upload
sftp = client.open_sftp()
sftp.put(LOCAL, REMOTE)
sftp.close()
print("Uploaded")

# Start
PYTHON = "/root/miniconda3/bin/python3"
cmd = f"cd /root/autodl-tmp/ccks && nohup {PYTHON} run_passage_llm.py > output/run_passage_llm.nohup 2>&1 &"
stdin, stdout, stderr = client.exec_command(cmd, timeout=10)
print("Started")

# Wait and verify
time.sleep(8)
stdin, stdout, stderr = client.exec_command("ps aux | grep run_passage_llm | grep -v grep | grep -v defunct", timeout=10)
ps = stdout.read().decode().strip()
print(f"Process: {'RUNNING' if ps else 'NOT RUNNING'}")

# Log tail
stdin, stdout, stderr = client.exec_command("tail -10 /root/autodl-tmp/ccks/output/run_passage_llm.log 2>/dev/null", timeout=10)
log = stdout.read().decode().strip()
print(f"Log: {log[:500] if log else 'empty'}")

# GPU memory
stdin, stdout, stderr = client.exec_command("nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null", timeout=10)
mem = stdout.read().decode().strip()
print(f"GPU memory: {mem}")

client.close()

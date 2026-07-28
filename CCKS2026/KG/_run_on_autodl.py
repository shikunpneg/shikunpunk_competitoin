"""在 AutoDL 上运行 passage LLM 抽取"""
import paramiko
import time
import re

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# Check Python version
stdin, stdout, stderr = client.exec_command("which python; python --version 2>&1", timeout=10)
print(stdout.read().decode())

# Run the script in background
cmd = "cd /root/autodl-tmp/ccks && nohup python run_passage_llm.py > output/run_passage_llm.nohup 2>&1 &"
stdin, stdout, stderr = client.exec_command(cmd, timeout=10)
print(f"Started: {stdout.read().decode()}")
print(f"Error: {stderr.read().decode()}")

# Wait a few seconds then check
time.sleep(5)

# Check if running
stdin, stdout, stderr = client.exec_command("ps aux | grep run_passage_llm | grep -v grep", timeout=10)
ps_out = stdout.read().decode()
print(f"Process check:\n{ps_out}")

# Check log progress
stdin, stdout, stderr = client.exec_command("tail -5 /root/autodl-tmp/ccks/output/run_passage_llm.nohup 2>/dev/null; tail -5 /root/autodl-tmp/ccks/output/run_passage_llm.log 2>/dev/null", timeout=10)
log_out = stdout.read().decode()
print(f"Log tail:\n{log_out}")

client.close()

print("\nScript running. Use python _check_progress.py to monitor.")

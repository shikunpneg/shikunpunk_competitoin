"""用完整路径在 AutoDL 上运行脚本"""
import paramiko
import time

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

PYTHON = "/root/miniconda3/bin/python3"

# Kill any previous run
client.exec_command("pkill -f run_passage_llm 2>/dev/null", timeout=5)
time.sleep(1)

# Run in background
cmd = f"cd /root/autodl-tmp/ccks && nohup {PYTHON} run_passage_llm.py > output/run_passage_llm.nohup 2>&1 &"
stdin, stdout, stderr = client.exec_command(cmd, timeout=10)
print("Command sent")

# Wait for startup  
time.sleep(10)

# Check process
stdin, stdout, stderr = client.exec_command(f"ps aux | grep run_passage_llm | grep -v grep", timeout=10)
ps_out = stdout.read().decode()
print(f"Process:\n{ps_out}")

# Check log
stdin, stdout, stderr = client.exec_command(f"tail -20 /root/autodl-tmp/ccks/output/run_passage_llm.log 2>/dev/null", timeout=10)
log_out = stdout.read().decode()
print(f"Log:\n{log_out}")

# Also check nohup for startup errors
stdin, stdout, stderr = client.exec_command(f"tail -5 /root/autodl-tmp/ccks/output/run_passage_llm.nohup 2>/dev/null", timeout=10)
nohup_out = stdout.read().decode()
print(f"Nohup:\n{nohup_out}")

client.close()

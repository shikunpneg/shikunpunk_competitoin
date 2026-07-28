"""监控 AutoDL 上的 passage 抽取进度"""
import paramiko
import time

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

def run(cmd):
    stdin, stdout, stderr = client.exec_command(cmd, timeout=15)
    out = stdout.read().decode('utf-8', errors='replace')
    err = stderr.read().decode('utf-8', errors='replace').strip()
    return out, err

# Check if running
out, _ = run("ps aux | grep run_passage_llm | grep -v grep | grep -v defunct")
if not out.strip():
    print("[NOT RUNNING] Process not found")
else:
    print("[RUNNING]")

# Check log progress (last 15 lines)
out, _ = run("tail -15 /root/autodl-tmp/ccks/output/run_passage_llm.log 2>/dev/null")
print("--- Log (last 15) ---")
print(out)

# Check GPU usage
out, _ = run("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null")
print(f"GPU: {out.strip()}")

# Check if output already exists
out, _ = run("ls -la /root/autodl-tmp/ccks/output/submit_passage_llm.jsonl 2>/dev/null")
if out.strip():
    print(f"Output exists: {out.strip()}")
else:
    print("Output not yet generated")

client.close()

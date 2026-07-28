"""持续监控抽取进度"""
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
    return stdout.read().decode('utf-8', errors='replace')

for i in range(20):  # 监控最多20次
    # Check process
    ps = run("ps aux | grep run_passage_llm | grep -v grep | grep -v defunct")
    if not ps.strip():
        print(f"[{i*30}s] PROCESS STOPPED!")
        break
    
    # Last 3 lines of log
    tail = run("tail -3 /root/autodl-tmp/ccks/output/run_passage_llm.log 2>/dev/null")
    lines = [l for l in tail.split('\n') if l.strip()]
    
    # Get latest line with progress
    for line in reversed(lines):
        if '/' in line and 'entities=' in line:
            print(f"[{i*30}s] {line}")
            break
    
    # Check output via wc
    output_exists = run("wc -l /root/autodl-tmp/ccks/output/llm_checkpoint.jsonl 2>/dev/null")
    if output_exists.strip():
        print(f"  {output_exists.strip()}")
    
    time.sleep(30)

# Final check
tail = run("tail -20 /root/autodl-tmp/ccks/output/run_passage_llm.log 2>/dev/null")
print("\n=== Final log ===")
print(tail)

client.close()

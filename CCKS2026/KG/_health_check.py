"""Full check of VL v3 status"""
import paramiko

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# VL v3 process
stdin, stdout, stderr = client.exec_command("ps aux | grep run_vl_v3 | grep -v grep | head -3", timeout=10)
v3 = stdout.read().decode().strip()

# Cache progress
stdin, stdout, stderr = client.exec_command("ls /root/autodl-tmp/ccks/output/vl_cache_v2/ 2>/dev/null | wc -l", timeout=10)
cnt = stdout.read().decode().strip()

# Log
stdin, stdout, stderr = client.exec_command("tail -5 /root/autodl-tmp/ccks/output/run_vl_v3.log 2>/dev/null", timeout=10)
log = stdout.read().decode('utf-8', errors='replace').strip()

# GPU
stdin, stdout, stderr = client.exec_command("nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader 2>/dev/null", timeout=10)
gpu = stdout.read().decode().strip()

# Disk
stdin, stdout, stderr = client.exec_command("df -h /root/autodl-tmp 2>/dev/null | tail -1", timeout=10)
disk = stdout.read().decode().strip()

# Passage LLM output file exists
stdin, stdout, stderr = client.exec_command("ls -la /root/autodl-tmp/ccks/output/submit_passage_llm.jsonl 2>/dev/null", timeout=10)
passage_file = stdout.read().decode().strip()

# Also check if there's still a v2 log
stdin, stdout, stderr = client.exec_command("ls /root/autodl-tmp/ccks/output/run_vl_v2.log 2>/dev/null && echo exists || echo", timeout=10)
v2_log = stdout.read().decode().strip()

client.close()

print("=" * 50)
print("SYSTEM HEALTH CHECK")
print("=" * 50)
print()
print("VL v3 process: " + ("RUNNING" if v3 else "STOPPED"))
print("VL v3 progress: " + cnt + "/202")
print("GPU: " + gpu)
print("Disk: " + disk)
print()
print("Last log lines:")
if log:
    for line in log.split('\n')[-5:]:
        print("  " + line)
else:
    print("  (empty)")
print()
print("Passage output: " + ("EXISTS" if passage_file else "MISSING"))
if passage_file:
    print("  " + passage_file)

# Check local submission files
import os
for f in ['submit_passage_llm.jsonl', 'submit_v1.jsonl', 'submit_bert_vl_v2.jsonl', 'submit_bert_vl_original.jsonl']:
    path = r'E:\ccks\KG\\' + f
    exists = os.path.exists(path)
    size = os.path.getsize(path) if exists else 0
    print(f'Local {f}: {"EXISTS" if exists else "MISSING"} ({size} bytes)')

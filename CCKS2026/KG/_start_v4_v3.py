"""Upload and start VL v4 on AutoDL with nohup + log"""
import paramiko, time, re

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# Kill old processes
_, o, _ = client.exec_command(
    "ps aux | grep run_vl_v4 | grep -v grep | awk '{print $2}' | xargs -r kill -9 2>/dev/null; echo done",
    timeout=10
)
print("Killed old processes")

# Clean v4 cache
_, o, _ = client.exec_command("rm -rf /root/autodl-tmp/ccks/output/vl_cache_v4/* 2>/dev/null; echo done", timeout=10)
print("Cleaned cache")

# Upload script
s = open(r'E:\ccks\KG\upload_run_vl.py', 'r', encoding='utf-8').read()
m = re.search(r"SCRIPT_CONTENT = r'''(.*?)'''", s, re.DOTALL)
if not m:
    print("FAILED to extract SCRIPT_CONTENT")
    client.close()
    exit(1)
script = m.group(1)

sftp = client.open_sftp()
with sftp.open("/root/autodl-tmp/ccks/run_vl_v4_autodl.py", 'w') as f:
    f.write(script)
sftp.close()
print(f"Uploaded: {len(script)} chars")

# Start via nohup using exec_command (short timeout, don't read stdout)
# Use '&' to background, '>/dev/null' to avoid pipe buffering
_, stdout, _ = client.exec_command(
    "cd /root/autodl-tmp/ccks && "
    "nohup /root/miniconda3/bin/python3 run_vl_v4_autodl.py "
    ">/root/autodl-tmp/ccks/output/run_vl_v4.log 2>&1 & "
    "echo PID=$!",
    timeout=15
)
pid = stdout.read().decode().strip()
print(f"Started: PID={pid}")

# Wait for model to load
time.sleep(120)

# Check status
_, o, _ = client.exec_command(
    "ps aux | grep run_vl_v4 | grep -v grep | head -3",
    timeout=10
)
proc = o.read().decode().strip()

_, o, _ = client.exec_command(
    "ls /root/autodl-tmp/ccks/output/vl_cache_v4/ 2>/dev/null | wc -l",
    timeout=10
)
cnt = o.read().decode().strip()

_, o, _ = client.exec_command(
    "tail -5 /root/autodl-tmp/ccks/output/run_vl_v4.log 2>/dev/null",
    timeout=10
)
log = o.read().decode('utf-8', errors='replace').strip()

_, o, _ = client.exec_command(
    "wc -c /root/autodl-tmp/ccks/output/run_vl_v4.log 2>/dev/null",
    timeout=10
)
log_size = o.read().decode().strip()

_, o, _ = client.exec_command(
    "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader",
    timeout=10
)
gpu = o.read().decode().strip()

print()
if proc:
    print(f"VL v4 RUNNING - Progress: {cnt}/202")
    print(f"GPU: {gpu}")
    if log:
        print(f"Log last lines: {log}")
    print(f"Log size: {log_size}")
else:
    print("VL v4 NOT running!")
    _, o, _ = client.exec_command(
        "cat /root/autodl-tmp/ccks/output/run_vl_v4.log 2>/dev/null",
        timeout=10
    )
    log_full = o.read().decode('utf-8', errors='replace').strip()
    if log_full:
        print("Full log:")
        for line in log_full.split('\n')[-20:]:
            print(f"  {line}")

client.close()

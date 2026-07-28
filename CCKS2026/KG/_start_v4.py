"""Extract SCRIPT_CONTENT from upload_run_vl.py and upload to AutoDL as v4"""
import re, os

# Extract SCRIPT_CONTENT
s = open(r'E:\ccks\KG\upload_run_vl.py', 'r', encoding='utf-8').read()
m = re.search(r"SCRIPT_CONTENT = r'''(.*?)'''", s, re.DOTALL)
if not m:
    print("FAILED to extract SCRIPT_CONTENT")
    exit(1)

script_content = m.group(1)
print(f"Extracted SCRIPT_CONTENT: {len(script_content)} chars")

# Verify the prompt change
at_least_count = script_content.count('至少')
print(f"'至少' occurrences in script: {at_least_count}")
# Show the lines with "至少"
for i, line in enumerate(script_content.split('\n')):
    if '至少' in line:
        print(f"  Line {i}: {line.strip()}")

# Now upload via SSH
import paramiko

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# Kill old processes
stdin, stdout, stderr = client.exec_command(
    "pkill -f run_vl_v3_autodl 2>/dev/null; pkill -f run_vl_target_attrs 2>/dev/null; echo killed",
    timeout=10
)
print(f"Killed old processes")

# Backup v2 cache and clean v4
stdin, stdout, stderr = client.exec_command(
    "mv /root/autodl-tmp/ccks/output/vl_cache_v2 /root/autodl-tmp/ccks/output/vl_cache_v2_bak2 2>/dev/null; "
    "rm -rf /root/autodl-tmp/ccks/output/vl_cache_v4 2>/dev/null; "
    "echo cleaned",
    timeout=10
)
print(f"Cleaned caches")

# Upload script
sftp = client.open_sftp()
with sftp.open("/root/autodl-tmp/ccks/run_vl_v4_autodl.py", 'w') as f:
    f.write(script_content)
sftp.close()
print(f"Uploaded run_vl_v4_autodl.py")

# Start with transport+pty (async)
transport = client.get_transport()
channel = transport.open_session()
channel.get_pty()
channel.exec_command(
    "cd /root/autodl-tmp/ccks && nohup /root/miniconda3/bin/python3 "
    "/root/autodl-tmp/ccks/run_vl_v4_autodl.py "
    "> /root/autodl-tmp/ccks/output/run_vl_v4.log 2>&1 &"
)
channel.close()
print("Start command sent (transport+pty)")

import time
time.sleep(20)

# Verify
stdin, stdout, stderr = client.exec_command(
    "ps aux | grep run_vl_v4 | grep -v grep | head -3", timeout=10
)
proc = stdout.read().decode().strip()

stdin, stdout, stderr = client.exec_command(
    "ls /root/autodl-tmp/ccks/output/vl_cache_v4/ 2>/dev/null | wc -l", timeout=10
)
cnt = stdout.read().decode().strip()

stdin, stdout, stderr = client.exec_command(
    "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader", timeout=10
)
gpu = stdout.read().decode().strip()

if proc:
    print(f"VL v4 RUNNING - Progress: {cnt}/202, GPU: {gpu}")
else:
    print("VL v4 NOT running - checking log...")
    stdin, stdout, stderr = client.exec_command(
        "tail -20 /root/autodl-tmp/ccks/output/run_vl_v4.log", timeout=10
    )
    print(stdout.read().decode('utf-8', errors='replace'))

client.close()

"""Upload fixed v4 and run directly via exec_command"""
import paramiko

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
print("Killed old processes:", o.read().decode().strip())

# Clean v4 cache
_, o, _ = client.exec_command("rm -rf /root/autodl-tmp/ccks/output/vl_cache_v4/* 2>/dev/null; echo done", timeout=10)
print("Cleaned cache:", o.read().decode().strip())

# Upload the fixed SCRIPT_CONTENT from upload_run_vl.py
import re
s = open(r'E:\ccks\KG\upload_run_vl.py', 'r', encoding='utf-8').read()
m = re.search(r"SCRIPT_CONTENT = r'''(.*?)'''", s, re.DOTALL)
if m:
    script = m.group(1)
    sftp = client.open_sftp()
    with sftp.open("/root/autodl-tmp/ccks/run_vl_v4_autodl.py", 'w') as f:
        f.write(script)
    sftp.close()
    print(f"Uploaded script: {len(script)} chars")
else:
    print("FAILED to extract SCRIPT_CONTENT")
    client.close()
    exit(1)

# Run directly via exec_command - this works (tested above)
# Redirect to log file AND keep stdout
print("\nStarting VL v4 on AutoDL...")
cmd = (
    "cd /root/autodl-tmp/ccks && "
    "CUDA_VISIBLE_DEVICES=0 /root/miniconda3/bin/python3 "
    "/root/autodl-tmp/ccks/run_vl_v4_autodl.py 2>&1"
)

stdin, stdout, stderr = client.exec_command(cmd, timeout=7200)
print("Running... (this will take ~30 min)")

# Read output in chunks to avoid timeout
import time
while True:
    if stdout.channel.exit_status_ready():
        break
    if stdout.channel.recv_ready():
        data = stdout.channel.recv(4096).decode('utf-8', errors='replace')
        print(data, end='', flush=True)
    time.sleep(5)

# Final output
remaining = stdout.read().decode('utf-8', errors='replace')
if remaining:
    print(remaining[-2000:])

exit_code = stdout.channel.recv_exit_status()
print(f"\nExit code: {exit_code}")

client.close()

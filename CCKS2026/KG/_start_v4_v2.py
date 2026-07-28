"""Start VL v4 on AutoDL with proper nohup"""
import paramiko, time

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# Write a wrapper script on AutoDL
wrapper_script = """#!/bin/bash
cd /root/autodl-tmp/ccks
nohup /root/miniconda3/bin/python3 /root/autodl-tmp/ccks/run_vl_v4_autodl.py > /root/autodl-tmp/ccks/output/run_vl_v4.log 2>&1 &
echo "PID=$!"
"""

sftp = client.open_sftp()
with sftp.open("/root/autodl-tmp/ccks/start_v4.sh", 'w') as f:
    f.write(wrapper_script)
sftp.close()

# Make executable
stdin, stdout, stderr = client.exec_command("chmod +x /root/autodl-tmp/ccks/start_v4.sh", timeout=10)
print("Wrapper script created")

# Kill any existing v4 processes
stdin, stdout, stderr = client.exec_command(
    "ps aux | grep run_vl_v4 | grep -v grep | awk '{print $2}' | xargs -r kill -9 2>/dev/null; echo done",
    timeout=15
)
print("Cleaned old processes")

# Clean v4 cache
stdin, stdout, stderr = client.exec_command("rm -rf /root/autodl-tmp/ccks/output/vl_cache_v4/* 2>/dev/null", timeout=10)
print("Cleaned cache")

# Use transport with get_pty but DON'T close channel - let exec read stdout
transport = client.get_transport()
channel = transport.open_session()
channel.get_pty()

# Run the wrapper - it will print PID and exit immediately
channel.exec_command("bash /root/autodl-tmp/ccks/start_v4.sh")

# Read the PID before closing
time.sleep(3)
if channel.recv_ready():
    result = channel.recv(4096).decode().strip()
    print(f"Start result: {result}")

channel.close()
print("Channel closed")

time.sleep(10)

# Check if running
stdin, stdout, stderr = client.exec_command(
    "ps aux | grep run_vl_v4 | grep -v grep | head -3",
    timeout=10
)
proc = stdout.read().decode().strip()

stdin, stdout, stderr = client.exec_command(
    "ls /root/autodl-tmp/ccks/output/vl_cache_v4/ 2>/dev/null | wc -l",
    timeout=10
)
cnt = stdout.read().decode().strip()

stdin, stdout, stderr = client.exec_command(
    "tail -5 /root/autodl-tmp/ccks/output/run_vl_v4.log 2>/dev/null",
    timeout=10
)
log = stdout.read().decode('utf-8', errors='replace').strip()

stdin, stdout, stderr = client.exec_command(
    "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader",
    timeout=10
)
gpu = stdout.read().decode().strip()

print()
if proc:
    print(f"VL v4 RUNNING - Progress: {cnt}/202")
    print(f"GPU: {gpu}")
    if log:
        print(f"Log: {log[-200:]}")
else:
    print("VL v4 NOT running!")
    if log:
        print("Log:")
        for line in log.split('\n')[-10:]:
            print(f"  {line}")

client.close()

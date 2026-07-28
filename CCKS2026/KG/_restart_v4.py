"""Kill old VL v4 process and restart with nohup"""
import paramiko, time

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# Kill all VL python processes
stdin, stdout, stderr = client.exec_command(
    "ps aux | grep python | grep run_vl | grep -v grep | awk '{print $2}' | xargs -r kill -9 2>/dev/null; echo done",
    timeout=15
)
print("Killed old VL processes:", stdout.read().decode().strip())

# Clean v4 cache
stdin, stdout, stderr = client.exec_command(
    "rm -rf /root/autodl-tmp/ccks/output/vl_cache_v4/* 2>/dev/null; echo done",
    timeout=10
)
print("Cleaned cache:", stdout.read().decode().strip())

# Wait for GPU memory to release
time.sleep(10)

# Check GPU
stdin, stdout, stderr = client.exec_command(
    "nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader",
    timeout=10
)
print("GPU:", stdout.read().decode().strip())

# Start with nohup + log file
transport = client.get_transport()
channel = transport.open_session()
channel.get_pty()
channel.exec_command(
    "cd /root/autodl-tmp/ccks && nohup /root/miniconda3/bin/python3 "
    "/root/autodl-tmp/ccks/run_vl_v4_autodl.py "
    ">/root/autodl-tmp/ccks/output/run_vl_v4.log 2>&1 &"
)
channel.close()
print("Start command sent (nohup + log)")

time.sleep(30)

# Check status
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
    "tail -3 /root/autodl-tmp/ccks/output/run_vl_v4.log 2>/dev/null",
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
        print(f"Log: {log}")
else:
    print("VL v4 NOT running!")
    # Read full log
    stdin, stdout, stderr = client.exec_command(
        "cat /root/autodl-tmp/ccks/output/run_vl_v4.log 2>/dev/null",
        timeout=10
    )
    log_full = stdout.read().decode('utf-8', errors='replace').strip()
    if log_full:
        print("Log (last 10 lines):")
        for line in log_full.split('\n')[-10:]:
            print(f"  {line}")

client.close()

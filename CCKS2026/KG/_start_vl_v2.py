"""Start VL v2 on AutoDL (fix python3 issue)"""
import paramiko, time

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# Kill old VL processes
stdin, stdout, stderr = client.exec_command("pkill -f upload_run_vl 2>/dev/null; pkill -f upload_run_vl_v2 2>/dev/null; sleep 2", timeout=10)
print("killed old processes")

# Find python3 path
stdin, stdout, stderr = client.exec_command("which python3 || which python", timeout=10)
py = stdout.read().decode().strip()
print("python path: " + py)

# Use miniconda python3 directly
py = "/root/miniconda3/bin/python3"
print("using: " + py)

# Fix permission first
stdin, stdout, stderr = client.exec_command("chmod +x /root/autodl-tmp/ccks/output/upload_run_vl_v2.py", timeout=10)
print("chmod done")

# Start VL v2
cmd = "cd /root/autodl-tmp/ccks && nohup " + py + " /root/autodl-tmp/ccks/output/upload_run_vl_v2.py > /root/autodl-tmp/ccks/output/run_vl_v2.log 2>&1 & echo PID:$!"
stdin, stdout, stderr = client.exec_command(cmd, timeout=10)
out = stdout.read().decode().strip()
print("start result: " + out)

time.sleep(15)

# Verify
stdin, stdout, stderr = client.exec_command("ps aux | grep upload_run_vl_v2 | grep -v grep", timeout=10)
proc = stdout.read().decode().strip()
print("VL v2: " + ("RUNNING" if proc else "NOT RUNNING"))

if not proc:
    stdin, stdout, stderr = client.exec_command("tail -20 /root/autodl-tmp/ccks/output/run_vl_v2.log", timeout=10)
    print("Log tail:")
    print(stdout.read().decode())

client.close()

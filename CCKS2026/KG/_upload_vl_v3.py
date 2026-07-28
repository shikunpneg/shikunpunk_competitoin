"""Upload fixed VL v3 script and run on AutoDL"""
import paramiko, time

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# Upload
sftp = client.open_sftp()
sftp.put("run_vl_v2_autodl.py", "/root/autodl-tmp/ccks/output/run_vl_v3_autodl.py")
sftp.close()
print("[OK] uploaded run_vl_v3_autodl.py")

# Rename old cache to avoid conflict
stdin, stdout, stderr = client.exec_command("mv /root/autodl-tmp/ccks/output/vl_cache_v2 /root/autodl-tmp/ccks/output/vl_cache_v2_bak 2>/dev/null; echo done", timeout=10)
print("[OK] backed up old v2 cache: " + stdout.read().decode().strip())

# Kill old processes
stdin, stdout, stderr = client.exec_command("pkill -f run_vl_v2_autodl 2>/dev/null; pkill -f run_vl_v3_autodl 2>/dev/null; sleep 2", timeout=10)
print("[OK] killed old processes")

# Start VL v3
transport = client.get_transport()
channel = transport.open_session()
channel.get_pty()
channel.exec_command("cd /root/autodl-tmp/ccks && nohup /root/miniconda3/bin/python3 /root/autodl-tmp/ccks/output/run_vl_v3_autodl.py > /root/autodl-tmp/ccks/output/run_vl_v3.log 2>&1 &")
channel.close()
print("[OK] start command sent")

time.sleep(15)

# Verify
stdin, stdout, stderr = client.exec_command("ps aux | grep run_vl_v3_autodl | grep -v grep", timeout=5)
proc = stdout.read().decode().strip()
if proc:
    print("[OK] VL v3 is RUNNING")
else:
    print("[FAIL] VL v3 NOT running")
    stdin, stdout, stderr = client.exec_command("tail -10 /root/autodl-tmp/ccks/output/run_vl_v3.log", timeout=5)
    print(stdout.read().decode())

# Show progress
stdin, stdout, stderr = client.exec_command("ls /root/autodl-tmp/ccks/output/vl_cache_v2/ 2>/dev/null | wc -l", timeout=5)
count = stdout.read().decode().strip()
print("Progress: " + count + "/202")

client.close()

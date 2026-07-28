"""Run VL v4 - upload first, then launch"""
import paramiko, time, re

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# Upload first (BEFORE killing anything)
s = open(r'E:\ccks\KG\upload_run_vl.py', 'r', encoding='utf-8').read()
m = re.search(r"SCRIPT_CONTENT = r'''(.*?)'''", s, re.DOTALL)
script = m.group(1)

sftp = client.open_sftp()
with sftp.open("/root/autodl-tmp/ccks/run_vl_v4_autodl.py", 'w') as f:
    f.write(script)
with sftp.open("/root/autodl-tmp/ccks/start_v4.sh", 'w') as f:
    f.write("#!/bin/bash\ncd /root/autodl-tmp/ccks\nnohup /root/miniconda3/bin/python3 run_vl_v4_autodl.py > /root/autodl-tmp/ccks/output/run_vl_v4.log 2>&1 &\necho $!\n")
sftp.close()
print("Uploaded")

# Kill old, clean, make executable
client.exec_command("chmod +x /root/autodl-tmp/ccks/start_v4.sh", timeout=5)
client.exec_command("pkill -f run_vl_v4 2>/dev/null; rm -rf /root/autodl-tmp/ccks/output/vl_cache_v4/* 2>/dev/null; echo clean", timeout=10)
print("Cleaned")

# Launch
try:
    client.exec_command("bash /root/autodl-tmp/ccks/start_v4.sh", timeout=3)
except:
    pass
print("Launched")

client.close()
time.sleep(60)

# Check
client2 = paramiko.SSHClient()
client2.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client2.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

proc = client2.exec_command("ps aux | grep run_vl_v4 | grep -v grep | awk '{print $2}'", timeout=10)[1].read().decode().strip()
cnt = client2.exec_command("ls /root/autodl-tmp/ccks/output/vl_cache_v4/ 2>/dev/null | wc -l", timeout=10)[1].read().decode().strip()
log = client2.exec_command("tail -3 /root/autodl-tmp/ccks/output/run_vl_v4.log 2>/dev/null", timeout=10)[1].read().decode('utf-8', errors='replace').strip()
gpu = client2.exec_command("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader", timeout=10)[1].read().decode().strip()

if proc:
    print(f"RUNNING PID={proc} Progress={cnt}/202 GPU={gpu}")
    if log: print(f"Log: {log[:200]}")
else:
    print("NOT RUNNING")
    full = client2.exec_command("cat /root/autodl-tmp/ccks/output/run_vl_v4.log", timeout=10)[1].read().decode('utf-8', errors='replace')
    if full: print(full[-1500:])
    else: print("(empty log)")

client2.close()

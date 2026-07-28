"""Simpler VL v4 starter - no stdout read"""
import paramiko, time, re

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# Upload script
s = open(r'E:\ccks\KG\upload_run_vl.py', 'r', encoding='utf-8').read()
m = re.search(r"SCRIPT_CONTENT = r'''(.*?)'''", s, re.DOTALL)
script = m.group(1) if m else None

sftp = client.open_sftp()
with sftp.open("/root/autodl-tmp/ccks/run_vl_v4_autodl.py", 'w') as f:
    f.write(script)
sftp.close()
print(f"Uploaded: {len(script)} chars")

# Start via transport+pty (no stdout read)
transport = client.get_transport()
channel = transport.open_session()
channel.get_pty()
channel.exec_command(
    "cd /root/autodl-tmp/ccks && "
    "nohup /root/miniconda3/bin/python3 run_vl_v4_autodl.py "
    ">/root/autodl-tmp/ccks/output/run_vl_v4.log 2>&1 &"
)
channel.close()
print("Start command sent (transport+pty)")

# Wait for model to load
time.sleep(120)

# Check status via separate exec_command
def run(cmd):
    i, o, e = client.exec_command(cmd, timeout=10)
    return o.read().decode('utf-8', errors='replace').strip()

proc = run("ps aux | grep run_vl_v4 | grep -v grep | head -3")
cnt = run("ls /root/autodl-tmp/ccks/output/vl_cache_v4/ 2>/dev/null | wc -l")
log = run("tail -5 /root/autodl-tmp/ccks/output/run_vl_v4.log 2>/dev/null")
log_size = run("wc -c /root/autodl-tmp/ccks/output/run_vl_v4.log 2>/dev/null")
gpu = run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader")

print()
if proc:
    print(f"VL v4 RUNNING - Progress: {cnt}/202")
    print(f"GPU: {gpu}")
    print(f"Log size: {log_size}")
    if log: print(f"Log: {log[-300:]}")
else:
    print("VL v4 NOT running!")
    if log:
        print("Log:")
        for line in log.split('\n')[-15:]:
            print(f"  {line}")

client.close()

"""Upload run_vl_v2_autodl.py and start on AutoDL"""
import paramiko, time

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# Upload the extracted VL script
sftp = client.open_sftp()
sftp.put("run_vl_v2_autodl.py", "/root/autodl-tmp/ccks/output/run_vl_v2_autodl.py")
sftp.close()
print("[OK] uploaded run_vl_v2_autodl.py")

# Kill old VL processes
stdin, stdout, stderr = client.exec_command("pkill -f upload_run_vl 2>/dev/null; pkill -f run_vl_v2_autodl 2>/dev/null; sleep 2", timeout=10)
print("[OK] killed old processes")

# Start VL v2 - use transport for nohup since exec_command may hang
transport = client.get_transport()
channel = transport.open_session()
channel.get_pty()
channel.exec_command("cd /root/autodl-tmp/ccks && nohup /root/miniconda3/bin/python3 /root/autodl-tmp/ccks/output/run_vl_v2_autodl.py > /root/autodl-tmp/ccks/output/run_vl_v2.log 2>&1 &")
channel.close()
print("[OK] start command sent")

time.sleep(15)

# Verify
stdin, stdout, stderr = client.exec_command("ps aux | grep run_vl_v2_autodl | grep -v grep", timeout=5)
proc = stdout.read().decode().strip()
if proc:
    print("[OK] VL v2 is RUNNING")
else:
    print("[FAIL] VL v2 NOT running")
    stdin, stdout, stderr = client.exec_command("tail -15 /root/autodl-tmp/ccks/output/run_vl_v2.log", timeout=5)
    print(stdout.read().decode())

client.close()

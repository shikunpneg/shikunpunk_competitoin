"""Start VL v3 with transport+pty method (same as v2 which worked)"""
import paramiko, time

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

transport = client.get_transport()
channel = transport.open_session()
channel.get_pty()
channel.exec_command(
    "cd /root/autodl-tmp/ccks && nohup /root/miniconda3/bin/python3 "
    "/root/autodl-tmp/ccks/output/run_vl_v3_autodl.py "
    "> /root/autodl-tmp/ccks/output/run_vl_v3.log 2>&1 &"
)
channel.close()
print("[OK] start command sent (transport+pty)")

time.sleep(20)

# Verify
stdin, stdout, stderr = client.exec_command(
    "ps aux | grep run_vl_v3_autodl | grep -v grep", timeout=10
)
proc = stdout.read().decode().strip()

stdin, stdout, stderr = client.exec_command(
    "ls /root/autodl-tmp/ccks/output/vl_cache_v2/ 2>/dev/null | wc -l", timeout=10
)
count = stdout.read().decode().strip()

if proc:
    print("[OK] VL v3 RUNNING - Progress:", count, "/ 202")
else:
    print("[FAIL] VL v3 not running")
    stdin, stdout, stderr = client.exec_command(
        "tail -20 /root/autodl-tmp/ccks/output/run_vl_v3.log", timeout=10
    )
    print(stdout.read().decode())

client.close()

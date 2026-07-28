"""上传并运行 raw output 测试"""
import paramiko

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"
LOCAL = r"E:\ccks\KG\_local_test_raw.py"
REMOTE = "/root/autodl-tmp/ccks/test_raw_output.py"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# Kill existing runs first
client.exec_command("pkill -f run_passage_llm 2>/dev/null", timeout=5)
import time
time.sleep(1)

# SFTP upload
sftp = client.open_sftp()
sftp.put(LOCAL, REMOTE)
sftp.close()
print("Uploaded")

# Run
stdin, stdout, stderr = client.exec_command(
    "cd /root/autodl-tmp/ccks && /root/miniconda3/bin/python3 test_raw_output.py 2>&1",
    timeout=180
)
out = stdout.read().decode('utf-8', errors='replace')
print(out)

client.close()

"""上传并运行聊天模板诊断"""
import paramiko

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

client.exec_command("pkill -f run_passage_llm 2>/dev/null", timeout=5)
import time; time.sleep(1)

sftp = client.open_sftp()
sftp.put(r"E:\ccks\KG\_local_chat_debug.py", "/root/autodl-tmp/ccks/chat_debug.py")
sftp.close()

stdin, stdout, stderr = client.exec_command(
    "/root/miniconda3/bin/python3 /root/autodl-tmp/ccks/chat_debug.py 2>&1", timeout=30
)
print(stdout.read().decode('utf-8', errors='replace'))

client.close()

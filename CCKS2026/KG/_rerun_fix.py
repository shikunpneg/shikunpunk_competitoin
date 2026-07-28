"""重新上传修复版 + 重启"""
import paramiko
import time

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# 杀旧进程
client.exec_command("pkill -f run_passage_llm 2>/dev/null", timeout=5)
time.sleep(2)

# 上传修复版
sftp = client.open_sftp()
sftp.put(r"E:\ccks\KG\_run_passage_llm.py", "/root/autodl-tmp/ccks/run_passage_llm.py")
sftp.close()
print("上传修复版完成!")

# 重启
cmd = (
    "cd /root/autodl-tmp/ccks && "
    "nohup /root/miniconda3/bin/python3 run_passage_llm.py "
    "> /root/autodl-tmp/ccks/output/run_passage_llm.log 2>&1 &"
)
client.exec_command(cmd, timeout=5)
time.sleep(3)

# 确认启动
stdin, stdout, stderr = client.exec_command(
    "ps aux | grep run_passage_llm | grep -v grep", timeout=10
)
print(f"进程: {stdout.read().decode().strip()}")

client.close()
print("完成!")

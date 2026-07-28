"""检查新版脚本启动后的输出"""
import paramiko
import time

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# 等几秒让模型加载
time.sleep(15)

# 看 log
stdin, stdout, stderr = client.exec_command(
    "tail -30 /root/autodl-tmp/ccks/output/run_passage_llm.log", timeout=15
)
log = stdout.read().decode('utf-8', errors='replace')
print("=== 最新 log (tail 30) ===")
print(log)

# 也看看进程还在不在
stdin, stdout, stderr = client.exec_command(
    "ps aux | grep run_passage_llm | grep -v grep | head -3", timeout=10
)
ps = stdout.read().decode()
print(f"\n进程: {ps.strip() if ps.strip() else '已终止!'}")

client.close()

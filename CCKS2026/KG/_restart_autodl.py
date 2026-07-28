"""停旧任务 → 上传新版脚本 → 重启 AutoDL"""
import paramiko
import time

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# 1. 读取旧 checkpoint（保留之前的进度）
stdin, stdout, stderr = client.exec_command(
    "wc -l /root/autodl-tmp/ccks/output/llm_checkpoint.jsonl 2>/dev/null || echo '0'",
    timeout=10
)
old_checkpoint_count = stdout.read().decode().strip()
print(f"旧 checkpoint 行数: {old_checkpoint_count}")

# 2. 杀掉旧进程
print("\n停旧进程...")
client.exec_command("pkill -f run_passage_llm 2>/dev/null", timeout=5)
time.sleep(2)

# 3. 确认 GPU 空出来了
stdin, stdout, stderr = client.exec_command(
    "nvidia-smi --query-gpu=memory.free --format=csv,noheader 2>/dev/null",
    timeout=10
)
mem_free = stdout.read().decode().strip()
print(f"GPU 空闲显存: {mem_free}")

# 4. 上传新版脚本
print("\n上传新版脚本...")
sftp = client.open_sftp()
sftp.put(r"E:\ccks\KG\_run_passage_llm.py", "/root/autodl-tmp/ccks/run_passage_llm.py")
sftp.close()
print("上传完成!")

# 5. 以 nohup 启动新版（后台）
print("\n启动新版脚本...")
cmd = (
    "cd /root/autodl-tmp/ccks && "
    "nohup /root/miniconda3/bin/python3 run_passage_llm.py "
    "> /root/autodl-tmp/ccks/output/run_passage_llm.log 2>&1 &"
)
stdin, stdout, stderr = client.exec_command(cmd, timeout=5)
time.sleep(3)

# 6. 确认进程已启动
stdin, stdout, stderr = client.exec_command(
    "ps aux | grep run_passage_llm | grep -v grep", timeout=10
)
ps_out = stdout.read().decode()
print(f"\n进程状态:\n{ps_out}")

# 7. 检查新 log 的第一行
stdin, stdout, stderr = client.exec_command(
    "head -5 /root/autodl-tmp/ccks/output/run_passage_llm.log", timeout=10
)
log_start = stdout.read().decode()
print(f"新 log 开头:\n{log_start}")

client.close()
print("\n=== 完成! ===")

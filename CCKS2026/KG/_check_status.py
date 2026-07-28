"""检查当前运行状态和质量"""
import paramiko

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# 当前进度
stdin, stdout, stderr = client.exec_command(
    "grep -c '^  \\[' /root/autodl-tmp/ccks/output/run_passage_llm.log 2>/dev/null", timeout=10
)
done = stdout.read().decode().strip()
print(f"已完成: {done}/200")

# 查看所有样本的实体/关系数
stdin, stdout, stderr = client.exec_command(
    "grep '^  \\[' /root/autodl-tmp/ccks/output/run_passage_llm.log | grep -v CHECKPOINT | head -20", timeout=10
)
print("\n=== 各样本详情 ===")
print(stdout.read().decode('utf-8', errors='replace'))

# 有无警告
stdin, stdout, stderr = client.exec_command(
    "grep 'WARN\\|PARSE' /root/autodl-tmp/ccks/output/run_passage_llm.log | head -10", timeout=10
)
warns = stdout.read().decode('utf-8', errors='replace')
if warns.strip():
    print(f"=== 警告 ===")
    print(warns)
else:
    print("无解析警告")

# 进程状态
stdin, stdout, stderr = client.exec_command(
    "ps aux | grep run_passage_llm | grep -v grep", timeout=10
)
ps = stdout.read().decode().strip()
print(f"\n进程: {'运行中' if ps else '已停止'}")

# GPU 使用率
stdin, stdout, stderr = client.exec_command(
    "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null", timeout=10
)
gpu = stdout.read().decode().strip()
print(f"GPU: {gpu}")

client.close()

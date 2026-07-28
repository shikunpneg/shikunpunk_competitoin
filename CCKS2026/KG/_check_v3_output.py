"""等模型加载完成，检查前几条输出"""
import paramiko
import time

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# 等模型加载
print("等待模型加载...")
time.sleep(20)

for attempt in range(5):
    stdin, stdout, stderr = client.exec_command(
        "grep -E '^  \\[' /root/autodl-tmp/ccks/output/run_passage_llm.log | tail -10", timeout=10
    )
    out = stdout.read().decode('utf-8', errors='replace')
    if out.strip():
        print(f"\n=== 前几条输出 ===")
        print(out)
        
        # 检查有无 WARN
        stdin, stdout, stderr = client.exec_command(
            "grep 'WARN' /root/autodl-tmp/ccks/output/run_passage_llm.log | tail -5", timeout=10
        )
        warns = stdout.read().decode('utf-8', errors='replace')
        if warns.strip():
            print(f"=== 警告 ===")
            print(warns)
        else:
            print("无解析失败!")
        break
    else:
        print(f"  等待中 ({attempt+1}/5)...")
        time.sleep(15)
else:
    print("超时，查看最新 log:")
    stdin, stdout, stderr = client.exec_command(
        "tail -10 /root/autodl-tmp/ccks/output/run_passage_llm.log", timeout=10
    )
    print(stdout.read().decode('utf-8', errors='replace'))

client.close()

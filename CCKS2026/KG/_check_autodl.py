"""检查 AutoDL 上的当前状态"""
import paramiko
import json

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

commands = [
    "cd /root/autodl-tmp/ccks && ls -la output/",
    "cd /root/autodl-tmp/ccks && ls -la submit_*.jsonl submit_*.csv 2>/dev/null",
    "cd /root/autodl-tmp/ccks && ls -la skill/ 2>/dev/null",
    "cd /root/autodl-tmp/ccks && ls -la *.py 2>/dev/null",
    "pip list 2>/dev/null | grep -i torch",
    "pip list 2>/dev/null | grep -i transformers",
    "pip list 2>/dev/null | grep -i ollama",
    "which ollama 2>/dev/null",
    "ollama list 2>/dev/null",
    "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null",
    "df -h /root/autodl-tmp/ 2>/dev/null",
]

for cmd in commands:
    stdin, stdout, stderr = client.exec_command(cmd, timeout=15)
    exit_code = stdout.channel.recv_exit_status()
    out = stdout.read().decode('utf-8', errors='replace').strip()
    err = stderr.read().decode('utf-8', errors='replace').strip()
    print(f"$ {cmd}")
    if out:
        print(out)
    if err:
        print(f"  [ERR] {err[:200]}")
    print()

client.close()

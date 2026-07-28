"""详细查看 AutoDL log 中的 warn 和错误"""
import paramiko

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

stdin, stdout, stderr = client.exec_command(
    "grep -E 'WARN|PARSE|OK' /root/autodl-tmp/ccks/output/run_passage_llm.log 2>/dev/null",
    timeout=15
)
out = stdout.read().decode('utf-8', errors='replace')
print("=== Warnings/Errors ===")
print(out)

# Also get current progress
stdin, stdout, stderr = client.exec_command(
    "tail -5 /root/autodl-tmp/ccks/output/run_passage_llm.log 2>/dev/null",
    timeout=15
)
print("=== Last 5 lines ===")
print(stdout.read().decode('utf-8', errors='replace'))

# Count done
stdin, stdout, stderr = client.exec_command(
    "grep -c 'entities=' /root/autodl-tmp/ccks/output/run_passage_llm.log 2>/dev/null",
    timeout=15
)
done = stdout.read().decode().strip()
print(f"Done: {done}/200")

client.close()

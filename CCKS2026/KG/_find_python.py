"""找 AutoDL 上的 Python"""
import paramiko

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

cmds = [
    "which python3 python3.10 python3.11 python3.12 2>/dev/null",
    "ls /usr/bin/python* 2>/dev/null",
    "ls /usr/local/bin/python* 2>/dev/null",
    "ls /opt/conda/bin/python* 2>/dev/null",
    "ls /root/miniconda3/bin/python* 2>/dev/null",
    "conda info --envs 2>/dev/null | head -20",
    "echo $PATH",
    "which pip pip3 2>/dev/null",
    "head -1 /root/autodl-tmp/ccks/run_vl_target_attrs.py",
]

for cmd in cmds:
    stdin, stdout, stderr = client.exec_command(cmd, timeout=10)
    out = stdout.read().decode('utf-8', errors='replace').strip()
    err = stderr.read().decode('utf-8', errors='replace').strip()
    print(f"$ {cmd}")
    if out:
        print(out[:500])
    if err:
        print(f"  [ERR] {err[:200]}")
    print()

client.close()

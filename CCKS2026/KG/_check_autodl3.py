"""检查 AutoDL 上的模型资源"""
import paramiko

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

def run(cmd):
    stdin, stdout, stderr = client.exec_command(cmd, timeout=30)
    out = stdout.read().decode('utf-8', errors='replace')
    err = stderr.read().decode('utf-8', errors='replace').strip()
    return out, err

cmds = [
    "ls -la /root/autodl-tmp/ccks/models/",
    "ls -la /root/autodl-tmp/ccks/models/bert_crf_ner/",
    "ls -la /root/autodl-tmp/ccks/models/bert_rel_clf/",
    "find / -maxdepth 4 -name 'Qwen*' -type d 2>/dev/null | head -10",
    "find /root/autodl-tmp/ -name '*.safetensors' -type f 2>/dev/null | head -10",
    "tail -100 /root/autodl-tmp/ccks/run_bert_pipeline.py",
    "head -60 /root/autodl-tmp/ccks/run_bert_pipeline.py",
    "grep -n 'model' /root/autodl-tmp/ccks/run_bert_pipeline.py | head -20",
]

for cmd in cmds:
    print(f"$ {cmd[:100]}")
    out, err = run(cmd)
    if out.strip():
        print(out[:2000])
    if err:
        print(f"  [ERR] {err[:200]}")
    print()

client.close()

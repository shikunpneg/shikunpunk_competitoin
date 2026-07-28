"""远程检查 AutoDL BERT pipeline 细节"""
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
    exit_code = stdout.channel.recv_exit_status()
    out = stdout.read().decode('utf-8', errors='replace')
    err = stderr.read().decode('utf-8', errors='replace').strip()
    return out, err

# 1. Read train_bert_ner_full.py
out, err = run("head -150 /root/autodl-tmp/ccks/train_bert_ner_full.py")
print("=== train_bert_ner_full.py (前150行) ===")
print(out[:3000])
print()

# 2. Read train_bert_rel_clf.py  
out, err = run("head -150 /root/autodl-tmp/ccks/train_bert_rel_clf.py")
print("=== train_bert_rel_clf.py (前150行) ===")
print(out[:3000])
print()

# 3. Read run_bert_pipeline.py
out, err = run("cat /root/autodl-tmp/ccks/run_bert_pipeline.py")
print("=== run_bert_pipeline.py ===")
print(out[:4000])
print()

# 4. Training log
out, err = run("cat /root/autodl-tmp/ccks/output/train_bert_ner.log")
print("=== train_bert_ner.log ===")
print(out[:1500])

out, err = run("cat /root/autodl-tmp/ccks/output/train_bert_rel.log")
print("=== train_bert_rel.log ===")
print(out[:1500])

# 5. Find model files
out, err = run("find /root/autodl-tmp/ -name '*.pt' -o -name '*.pth' -o -name 'pytorch_model.bin' 2>/dev/null | head -10")
print("=== 模型文件 ===")
print(out[:500])

client.close()

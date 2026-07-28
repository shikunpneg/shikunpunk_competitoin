"""详细检查 test_b 图片样本"""
import paramiko

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

cmd = r"""/root/miniconda3/bin/python3 -c "
import json
with open('/root/autodl-tmp/ccks/dataset/test_b.jsonl', encoding='utf-8') as f:
    lines = f.readlines()
print(f'总样本: {len(lines)}')

# 检查所有非 passage 样本的字段
no_passage = []
for l in lines:
    d = json.loads(l)
    if not d.get('passage'):
        no_passage.append(d)

print(f'无 passage 样本: {len(no_passage)}')

# 看第一个无 passage 样本的结构
if no_passage:
    d = no_passage[0]
    print(f'=== 无 passage 样本 keys ===')
    print(list(d.keys()))
    print(f'=== ID: {d[\"id\"]} ===')
    print(json.dumps(d, ensure_ascii=False, indent=2)[:500])

# 检查所有图片相关字段
for l in lines[:10]:
    d = json.loads(l)
    if not d.get('passage'):
        print(f'\n无 passage ID={d[\"id\"]}: keys={list(d.keys())}')
        # 打印完整结构
        print(json.dumps(d, ensure_ascii=False)[:300])
        break
"
"""
stdin, stdout, stderr = client.exec_command(cmd, timeout=20)
out = stdout.read().decode('utf-8', errors='replace')
err = stderr.read().decode('utf-8', errors='replace')
print(out)
if err:
    print(f"[ERR] {err[:1000]}")

client.close()

"""检查和修复 VL target_attrs 格式 + 评分估算"""
import json
import paramiko

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# 1. 下载 submit_bert_vl.jsonl (原始正确格式)
stdin, stdout, stderr = client.exec_command('cat /root/autodl-tmp/ccks/output/submit_bert_vl.jsonl', timeout=30)
raw = stdout.read().decode('utf-8', errors='replace')

with open('submit_bert_vl_original.jsonl', 'w', encoding='utf-8') as f:
    f.write(raw)

lines = [json.loads(l) for l in raw.strip().split('\n') if l.strip()]
imgs = [l for l in lines if not l['id'].startswith('p_')]
print(f"原始 submit_bert_vl.jsonl: {len(lines)} 条, 图片 {len(imgs)} 条")

# 2. 验证格式是否正确
print("\n=== 原始 VL 格式验证 ===")
correct = 0
wrong_format = 0
for img in imgs:
    ta = img['target_attrs']
    t = img.get('type', '')
    if t == 'architectural_spot':
        if 'architectural_type' in ta and isinstance(ta['architectural_type'], dict):
            correct += 1
        else:
            wrong_format += 1
            print(f"  WRONG {img['id']}: keys={list(ta.keys())}")
    elif t == 'artifacts':
        if 'artifacts_type' in ta and isinstance(ta['artifacts_type'], dict):
            correct += 1
        else:
            wrong_format += 1
            print(f"  WRONG {img['id']}: keys={list(ta.keys())}")
    elif t == 'landscape':
        if 'landscape_type' in ta and isinstance(ta['landscape_type'], dict):
            correct += 1
        else:
            wrong_format += 1
            print(f"  WRONG {img['id']}: keys={list(ta.keys())}")

print(f"\n格式正确: {correct}/{len(imgs)}")
print(f"格式错误: {wrong_format}/{len(imgs)}")

# 3. 展示一些样例
print("\n=== 样例展示 ===")
for img in imgs[:3]:
    ta = img['target_attrs']
    print(f"\n{img['id']} ({img.get('type','')}):")
    for k, v in ta.items():
        if isinstance(v, dict):
            print(f"  {k}: dict {json.dumps(v, ensure_ascii=False)[:100]}")
        elif isinstance(v, list):
            print(f"  {k}: list[{len(v)}] {json.dumps(v[:2], ensure_ascii=False)[:100]}")
        else:
            print(f"  {k}: {str(v)[:50]}")

# 4. 看看有没有 submit_passage_llm.jsonl
stdin, stdout, stderr = client.exec_command('ls -la /root/autodl-tmp/ccks/output/submit_passage_llm.jsonl 2>/dev/null; ls -la /root/autodl-tmp/ccks/output/submit_passage_llm.csv 2>/dev/null', timeout=10)
print(f"\n=== passage LLM 结果检查 ===")
print(stdout.read().decode())

client.close()

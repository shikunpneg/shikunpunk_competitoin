"""
VL v2 完成后：下载 VL v2 结果 → 合并新passage → 生成 submit_v2.jsonl
"""
import json, os, paramiko

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

OUTPUT_DIR = "/root/autodl-tmp/ccks/output"
LOCAL_DIR = r"E:\ccks\KG"

def ssh():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)
    return c

def download(remote_path, local_path):
    c = ssh()
    sftp = c.open_sftp()
    sftp.get(remote_path, local_path)
    sftp.close()
    c.close()
    print(f"  ↓ {local_path}")

# 1. 检查 VL v2 是否完成
print("检查 VL v2 完成状态...")
c = ssh()
stdin, stdout, stderr = c.exec_command(
    'ls /root/autodl-tmp/ccks/output/vl_cache_v2/ 2>/dev/null | wc -l', timeout=10
)
count = int(stdout.read().decode().strip())
c.close()

print(f"  VL v2 缓存: {count}/202")
if count < 202:
    print(f"  ⚠️  未完成！还差 {202-count} 张")
    # 检查进程
    c = ssh()
    stdin, stdout, stderr = c.exec_command(
        'ps aux | grep upload_run_vl_v2 | grep -v grep', timeout=10
    )
    proc = stdout.read().decode().strip()
    c.close()
    if proc:
        print("  VL v2 仍在运行中，请等待...")
    else:
        print("  ⚠️  进程已停止，可能出错了")
    exit(1)

print("  ✅ VL v2 已完成!")

# 2. 下载 VL v2 结果（submit_bert_vl.jsonl 已写出到原路径，但cache不同）
# 实际上 upload_run_vl.py 的输出文件名是固定的 submit_bert_vl.jsonl，但因为cache用了 v2，结果不同
# 但由于输出文件名相同，我们需要先下载
download(f"{OUTPUT_DIR}/submit_bert_vl.jsonl",
         os.path.join(LOCAL_DIR, "submit_bert_vl_v2.jsonl"))

# 也下载 cache 列表用于验证
c = ssh()
stdin, stdout, stderr = c.exec_command(
    'ls /root/autodl-tmp/ccks/output/vl_cache_v2/ 2>/dev/null', timeout=10
)
cache_files = stdout.read().decode().strip().split('\n')
c.close()
print(f"  cache文件数: {len(cache_files)}")

# 3. 检查 VL v2 结果格式
with open(os.path.join(LOCAL_DIR, "submit_bert_vl_v2.jsonl"), 'r', encoding='utf-8') as f:
    v2_lines = [json.loads(l) for l in f if l.strip()]
v2_imgs = [l for l in v2_lines if not l['id'].startswith('p_')]
has_ta = sum(1 for l in v2_imgs if l.get('target_attrs'))
correct_format = 0
for l in v2_imgs:
    ta = l['target_attrs']
    pid_prefix = l['id'].split('_')[0]
    if pid_prefix == 't1' and 'architectural_type' in ta and isinstance(ta['architectural_type'], dict):
        correct_format += 1
    elif pid_prefix == 't2' and 'artifacts_type' in ta and isinstance(ta['artifacts_type'], dict):
        correct_format += 1
    elif pid_prefix == 't3' and 'landscape_type' in ta and isinstance(ta['landscape_type'], dict):
        correct_format += 1
print(f"  VL v2: {len(v2_imgs)} 图片, {has_ta} 有target_attrs, {correct_format} 格式正确")

# 4. 构建 v2 提交文件
with open(os.path.join(LOCAL_DIR, "submit_passage_llm.jsonl"), 'r', encoding='utf-8') as f:
    passage_lines = [json.loads(l) for l in f if l.strip()]
passage_map = {l['id']: l for l in passage_lines if l['id'].startswith('p_')}
v2_img_map = {l['id']: l for l in v2_imgs}

with open(os.path.join(LOCAL_DIR, "dataset-b", "dataset", "test_b.jsonl"), 'r', encoding='utf-8') as f:
    test_b = [json.loads(l) for l in f if l.strip()]

v2_results = []
for s in test_b:
    pid = s['id']
    if pid.startswith('p_') and pid in passage_map:
        p = passage_map[pid]
        v2_results.append({
            "id": pid,
            "entities": p.get('entities', []),
            "relations": p.get('relations', []),
            "target_attrs": {}
        })
    elif pid in v2_img_map:
        v2_results.append(v2_img_map[pid])
    else:
        print(f"  ⚠️  未找到 {pid}")
        v2_results.append({"id": pid, "entities": [], "relations": [], "target_attrs": {}})

v2_path = os.path.join(LOCAL_DIR, "submit_v2.jsonl")
with open(v2_path, 'w', encoding='utf-8') as f:
    for r in v2_results:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

print(f"\n✅ submit_v2.jsonl 已生成: {len(v2_results)} 条")
print(f"   passage: {sum(1 for r in v2_results if r['id'].startswith('p_'))}")
print(f"   图片: {sum(1 for r in v2_results if not r['id'].startswith('p_'))}")
print(f"\n📊 质量摘要:")
print(f"   新版VL unique_specific_feature: {len(set(sf for r in v2_results if not r['id'].startswith('p_') for vf in r.get('target_attrs',{}).get('visual_features',[]) if isinstance(vf,dict) for sf in [vf.get('specific_feature','')] if sf))}")

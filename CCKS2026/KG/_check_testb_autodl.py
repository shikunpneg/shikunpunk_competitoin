"""查看 AutoDL 上 test_b 的 passage 风格"""
import paramiko

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# 检查 test_b 文件
stdin, stdout, stderr = client.exec_command(
    "ls -la /root/autodl-tmp/ccks/dataset/ 2>&1", timeout=10
)
print("=== dataset 目录 ===")
print(stdout.read().decode('utf-8', errors='replace'))

# 打开 test_b 看结构
cmd = r"""
/root/miniconda3/bin/python3 -c "
import json
with open('/root/autodl-tmp/ccks/dataset/test_b.jsonl', encoding='utf-8') as f:
    lines = f.readlines()
print(f'总样本: {len(lines)}')

# 统计 passage/图片
has_passage = 0
has_images = 0
for l in lines:
    d = json.loads(l)
    if d.get('passage'): has_passage += 1
    if d.get('images'): has_images += 1
print(f'有passage: {has_passage}, 有图片: {has_images}')

# 展示不同风格的 passage（文旅类 vs 其他类）
tourism_kw = ['游', '景', '村', '山', '湖', '园', '寺', '塔', '楼', '桥', '古镇', '文物', '遗产', '文化', '历史', '建筑']
tourism = []
general = []
for l in lines:
    d = json.loads(l)
    if d.get('passage'):
        if any(kw in d['passage'] for kw in tourism_kw):
            tourism.append(d)
        else:
            general.append(d)
    if len(tourism) >= 3 and len(general) >= 3:
        break

print('\n=== 文旅风格样本 ===')
for d in tourism[:3]:
    print(f'\n--- ID: {d[\"id\"]} ---')
    print(f'Passage ({len(d[\"passage\"])}字):')
    print(d['passage'][:400])
    print('...')

print('\n=== 非文旅风格样本 ===')
for d in general[:3]:
    print(f'\n--- ID: {d[\"id\"]} ---')
    print(f'Passage ({len(d[\"passage\"])}字):')
    print(d['passage'][:400])
    print('...')

# 展示图片样本结构
print('\n=== 图片样本结构 ===')
for l in lines:
    d = json.loads(l)
    if d.get('images'):
        print(f'\n--- ID: {d[\"id\"]} ---')
        print(f'图片数: {len(d[\"images\"])}')
        for img in d['images'][:2]:
            print(f'  image_url: {img.get(\"image_url\", \"\")[:80]}')
        print(f'passage: {d.get(\"passage\", \"N/A\")[:200]}')
        break

# PS: passage 长度分布
lengths = [len(json.loads(l).get('passage','')) for l in lines if json.loads(l).get('passage')]
if lengths:
    lengths.sort()
    print(f'\n=== Passage 长度分布 ===')
    print(f'最短: {lengths[0]}, 最长: {lengths[-1]}, 中位数: {lengths[len(lengths)//2]}, 平均: {sum(lengths)//len(lengths)}')
    print(f'前10最长: {lengths[-10:]}')
"
"""
stdin, stdout, stderr = client.exec_command(cmd, timeout=30)
out = stdout.read().decode('utf-8', errors='replace')
err = stderr.read().decode('utf-8', errors='replace')
print(out)
if err:
    print(f"[ERR] {err[:1000]}")

client.close()

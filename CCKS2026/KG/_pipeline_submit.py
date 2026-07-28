"""
CCKS pipeline: download passage results, merge with old VL, upload new VL script
"""
import json, os, time, paramiko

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

def exec_cmd(cmd, timeout=30):
    c = ssh()
    stdin, stdout, stderr = c.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode('utf-8', errors='replace')
    err = stderr.read().decode('utf-8', errors='replace')
    c.close()
    return out.strip(), err.strip()

def download(remote, local):
    c = ssh()
    sftp = c.open_sftp()
    sftp.get(remote, local)
    sftp.close()
    c.close()
    print("  [OK] download " + local)

def upload(local, remote):
    c = ssh()
    sftp = c.open_sftp()
    sftp.put(local, remote)
    sftp.close()
    c.close()
    print("  [OK] upload " + remote)

# Check passage LLM finished
out, _ = exec_cmd("ps aux | grep run_passage_llm | grep -v grep | wc -l")
print("[Step 0] passage LLM status: " + ("finished" if out == "0" else "running"))

if out != "0":
    print("Waiting for passage LLM to finish...")
    for attempt in range(30):
        out, _ = exec_cmd("ps aux | grep run_passage_llm | grep -v grep | wc -l")
        if out == "0":
            print("  passage LLM finished")
            break
        prog, _ = exec_cmd("grep -c '^  \\[' " + OUTPUT_DIR + "/run_passage_llm.log 2>/dev/null")
        print("  progress: " + (prog or "0") + "/200, waiting...")
        time.sleep(20)

# Check output file exists
out, _ = exec_cmd("ls -la " + OUTPUT_DIR + "/submit_passage_llm.jsonl 2>/dev/null")
if not out:
    print("[ERROR] submit_passage_llm.jsonl not found!")
    print("Checking fallback...")
    out, _ = exec_cmd("ls -la " + OUTPUT_DIR + "/submit_passage_llm.csv 2>/dev/null")
    if out:
        print("Found csv, need conversion")
    else:
        print("No output files found")
    exit(1)
print("[OK] output exists: " + out[:80])

# Step 1: Download passage LLM results
print("\n[Step 1] Downloading passage LLM results")
download(OUTPUT_DIR + "/submit_passage_llm.jsonl",
         LOCAL_DIR + "/submit_passage_llm.jsonl")

with open(LOCAL_DIR + "/submit_passage_llm.jsonl", 'r', encoding='utf-8') as f:
    lines = [json.loads(l) for l in f if l.strip()]
passage = [l for l in lines if l['id'].startswith('p_')]
ents = sum(len(l.get('entities',[])) for l in passage)
rels = sum(len(l.get('relations',[])) for l in passage)
print("  downloaded: " + str(len(passage)) + " passages, " + str(ents) + " entities, " + str(rels) + " relations")

# Step 2: Merge with old VL -> submit_v1.jsonl
print("\n[Step 2] Merging passage + old VL -> submit_v1.jsonl")

with open(LOCAL_DIR + "/submit_bert_vl_original.jsonl", 'r', encoding='utf-8') as f:
    old_vl = [json.loads(l) for l in f if l.strip()]
old_vl_attrs = {l['id']: l.get('target_attrs', {}) for l in old_vl if not l['id'].startswith('p_')}
print("  old VL images with attrs: " + str(len(old_vl_attrs)))

with open(LOCAL_DIR + "/dataset-b/dataset/test_b.jsonl", 'r', encoding='utf-8') as f:
    test_b = [json.loads(l) for l in f if l.strip()]

passage_map = {l['id']: l for l in passage}
v1 = []
for s in test_b:
    pid = s['id']
    if pid.startswith('p_') and pid in passage_map:
        p = passage_map[pid]
        v1.append({"id": pid, "entities": p.get('entities', []),
                    "relations": p.get('relations', []), "target_attrs": {}})
    elif pid in old_vl_attrs:
        v1.append({"id": pid, "entities": [], "relations": [],
                    "target_attrs": old_vl_attrs[pid]})
    else:
        v1.append({"id": pid, "entities": [], "relations": [], "target_attrs": {}})

v1_path = LOCAL_DIR + "/submit_v1.jsonl"
with open(v1_path, 'w', encoding='utf-8') as f:
    for r in v1:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

v1_img_ok = sum(1 for r in v1 if not r['id'].startswith('p_') and r.get('target_attrs'))
print("[OK] submit_v1.jsonl: " + str(len(v1)) + " total, " + str(v1_img_ok) + "/" + str(len([r for r in v1 if not r['id'].startswith('p_')])) + " images with attrs")

# Step 3: Upload new VL script and start
print("\n[Step 3] Uploading new VL script + starting VL v2")

# The file locally already has optimized prompts + postprocessing
# Just ensure cache dir is v2
script_path = LOCAL_DIR + "/upload_run_vl.py"
with open(script_path, 'r', encoding='utf-8') as f:
    content = f.read()

# Edit CACHE_DIR to use v2
if 'vl_cache_v2' not in content:
    # Replace the CACHE_DIR line
    if 'CACHE_DIR' in content:
        lines = content.split('\n')
        new_lines = []
        for line in lines:
            if 'CACHE_DIR' in line and 'vl_cache' in line and 'vl_cache_v2' not in line:
                line = line.replace('vl_cache', 'vl_cache_v2')
            new_lines.append(line)
        content = '\n'.join(new_lines)
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(content)
        print("  CACHE_DIR set to vl_cache_v2")

upload(script_path, OUTPUT_DIR + "/upload_run_vl_v2.py")

# Kill old VL if any
exec_cmd("pkill -f upload_run_vl 2>/dev/null; sleep 2")

# Start new VL in background
c = ssh()
nohup_cmd = "cd /root/autodl-tmp/ccks && nohup python " + OUTPUT_DIR + "/upload_run_vl_v2.py > " + OUTPUT_DIR + "/run_vl_v2.log 2>&1 &"
stdin, stdout, stderr = c.exec_command(nohup_cmd, timeout=10)
c.close()

time.sleep(5)
out, _ = exec_cmd("ps aux | grep upload_run_vl_v2 | grep -v grep | head -1")
if out:
    print("  [OK] VL v2 started: " + out[:60])
else:
    print("  [WARN] check log:")
    out, _ = exec_cmd("tail -5 " + OUTPUT_DIR + "/run_vl_v2.log")
    print(out)

print("\n========== Pipeline complete ==========")
print("submit_v1.jsonl ready for #1 submission")
print("Monitor VL v2: python _monitor_vl.py")
print("After VL v2 done: python _merge_v2.py")

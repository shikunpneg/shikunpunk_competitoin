"""Debug and start VL v3 on AutoDL"""
import paramiko, time

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# First check: can we import the script modules?
stdin, stdout, stderr = client.exec_command(
    "cd /root/autodl-tmp/ccks && /root/miniconda3/bin/python3 -c "
    "'import os,sys,json,re,time; from PIL import Image; from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor; print(\"imports ok\")'",
    timeout=30
)
out = stdout.read().decode().strip()
err = stderr.read().decode().strip()
print("Import test:", out)
if err:
    print("STDERR:", err[:200])

if "imports ok" in out:
    # Start script
    stdin, stdout, stderr = client.exec_command(
        "cd /root/autodl-tmp/ccks && nohup /root/miniconda3/bin/python3 "
        "/root/autodl-tmp/ccks/output/run_vl_v3_autodl.py "
        "> /root/autodl-tmp/ccks/output/run_vl_v3.log "
        "2>&1 & echo PID:$!",
        timeout=15
    )
    pid = stdout.read().decode().strip()
    print("Start result:", pid)

    time.sleep(15)

    # Verify
    stdin, stdout, stderr = client.exec_command(
        "ps aux | grep run_vl_v3 | grep -v grep", timeout=10
    )
    proc = stdout.read().decode().strip()
    print("VL v3:", "RUNNING" if proc else "DEAD")

    if proc:
        stdin, stdout, stderr = client.exec_command(
            "ls /root/autodl-tmp/ccks/output/vl_cache_v2/ 2>/dev/null | wc -l", timeout=10
        )
        count = stdout.read().decode().strip()
        print("Progress:", count, "/ 202")
    else:
        stdin, stdout, stderr = client.exec_command(
            "tail -30 /root/autodl-tmp/ccks/output/run_vl_v3.log", timeout=10
        )
        print("Log:")
        print(stdout.read().decode())
else:
    print("Import test FAILED")

client.close()

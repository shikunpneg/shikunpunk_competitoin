"""Monitor VL v2 progress"""
import paramiko

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# progress
stdin, stdout, stderr = client.exec_command("ls /root/autodl-tmp/ccks/output/vl_cache_v2/ 2>/dev/null | wc -l", timeout=10)
done = stdout.read().decode().strip()
print("VL v2 progress: " + str(done) + "/202")

# process
stdin, stdout, stderr = client.exec_command("ps aux | grep run_vl_v2_autodl | grep -v grep", timeout=5)
proc = stdout.read().decode().strip()
print("Process: " + ("running" if proc else "stopped"))

# log last non-empty line
stdin, stdout, stderr = client.exec_command("grep -v '^$' /root/autodl-tmp/ccks/output/run_vl_v2.log 2>/dev/null | tail -3", timeout=5)
log = stdout.read().decode('utf-8', errors='replace').strip()
if log:
    print("Last log lines:")
    for line in log.split('\n'):
        print("  " + line)

# GPU
stdin, stdout, stderr = client.exec_command("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null", timeout=10)
gpu = stdout.read().decode().strip()
print("GPU: " + gpu)

client.close()

"""Upload and debug VL v4 issues on AutoDL"""
import paramiko

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# Upload test script
sftp = client.open_sftp()
sftp.put(r'E:\ccks\KG\_test_vl_remote.py', '/root/autodl-tmp/ccks/test_vl.py')
sftp.close()

# Also read the main script and fix device_map
_, o, _ = client.exec_command('head -10 /root/autodl-tmp/ccks/run_vl_v4_autodl.py', timeout=10)
print("Script start:", o.read().decode().strip()[:200])

# Run test
print("\nRunning model test...")
_, o, e = client.exec_command('cd /root/autodl-tmp/ccks && CUDA_VISIBLE_DEVICES=0 /root/miniconda3/bin/python3 test_vl.py 2>&1', timeout=180)
out = o.read().decode('utf-8', errors='replace')
print(out)
err = e.read().decode('utf-8', errors='replace')
if err: print("STDERR:", err[:500])

client.close()

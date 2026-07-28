"""SSH 连接 AutoDL 服务器，执行命令"""
import paramiko
import sys
import json

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

def run_cmd(client, cmd, timeout=60):
    """在服务器上执行命令并返回输出"""
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    exit_code = stdout.channel.recv_exit_status()
    out = stdout.read().decode('utf-8', errors='replace').strip()
    err = stderr.read().decode('utf-8', errors='replace').strip()
    return exit_code, out, err

def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "echo 'NO COMMAND'"
    
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        print(f"连接 {HOST}:{PORT} ...", flush=True)
        client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)
        print("已连接!", flush=True)
        
        code, out, err = run_cmd(client, cmd)
        
        if out:
            print(out, flush=True)
        if err:
            print(f"[STDERR] {err}", flush=True)
        print(f"\n[Exit code: {code}]", flush=True)
        
    except Exception as e:
        print(f"[SSH 错误] {e}", flush=True)
        sys.exit(1)
    finally:
        client.close()

if __name__ == '__main__':
    main()

"""定期检查 AutoDL 抽取进度和质量
用法: python _monitor.py
"""
import json
import paramiko
from datetime import datetime

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

def main():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=15)

    now = datetime.now().strftime("%H:%M:%S")
    
    # 进程状态
    stdin, stdout, stderr = client.exec_command('ps aux | grep [r]un_passage_llm | head -3', timeout=10)
    ps = stdout.read().decode().strip()
    running = bool(ps)
    
    # GPU
    stdin, stdout, stderr = client.exec_command(
        'nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader', timeout=10
    )
    gpu = stdout.read().decode().strip()
    
    # 进度行
    stdin, stdout, stderr = client.exec_command(
        "grep -E '^  \\[([0-9]+)/([0-9]+)\\]' /root/autodl-tmp/ccks/output/run_passage_llm.log", timeout=10
    )
    lines = stdout.read().decode('utf-8', errors='replace').strip().split('\n')
    lines = [l for l in lines if l.strip() and 'CHECKPOINT' not in l]
    
    total_ents = 0
    total_rels = 0
    json_fails = 0
    
    for l in lines:
        parts = l.split()
        for i, p in enumerate(parts):
            if p.startswith('entities='):
                total_ents += int(p.split('=')[1].rstrip(','))
            elif p.startswith('relations='):
                total_rels += int(p.split('=')[1].rstrip(','))
    
    # JSON 解析失败数
    stdin, stdout, stderr = client.exec_command(
        "grep -c 'WARN' /root/autodl-tmp/ccks/output/run_passage_llm.log", timeout=10
    )
    warns = stdout.read().decode().strip()
    json_fails = int(warns) if warns.isdigit() else 0
    
    # 总完成数（去重）
    done_ids = set()
    for l in lines:
        for p in l.split():
            if p.startswith('p_') or p.startswith('t2_'):
                done_ids.add(p.rstrip(','))
                break
    done = len(done_ids)
    
    # ===== 输出 =====
    status = "[RUNNING]" if running else "[STOPPED]"
    print(f"\n{'='*50}")
    print(f"  CCKS 抽取监控 | {now} | {status}")
    print(f"{'='*50}")
    print(f"  进度: {done}/200 ({done/200*100:.0f}%)")
    print(f"  GPU: {gpu}")
    if done > 0:
        avg_ents = total_ents / done
        avg_rels = total_rels / done
        print(f"  平均: {avg_ents:.1f} 实体/条, {avg_rels:.1f} 关系/条")
        print(f"  JSON解析失败: {json_fails}/{done} ({json_fails/done*100:.1f}%)")
    
    if lines:
        last = lines[-1] if len(lines) <= 20 else f"... (共{len(lines)}行)\n{lines[-1]}"
        print(f"\n  最新: {last[:120]}")
    
    client.close()

if __name__ == '__main__':
    main()

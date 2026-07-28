"""监控 v2.2 运行状态 - 每30秒检查 cache/log"""
import os, time, json
from datetime import datetime

CACHE = r'E:\ccks\KG\cache_b_v22'
LOG = r'E:\ccks\KG\run_log_v22.txt'

def status():
    if not os.path.exists(CACHE):
        return None
    files = os.listdir(CACHE)
    p = [f for f in files if f.startswith('p_')]
    t = [f for f in files if f.startswith('t_')]

    # 统计 ents/rels/vf
    p_ents, p_rels, t_vf = 0, 0, 0
    samples = []
    for f in p:
        try:
            with open(f'{CACHE}/{f}', encoding='utf-8') as fp:
                d = json.load(fp)
            p_ents += len(d.get('entities', []))
            p_rels += len(d.get('relations', []))
        except: pass
    for f in t:
        try:
            with open(f'{CACHE}/{f}', encoding='utf-8') as fp:
                d = json.load(fp)
            if isinstance(d, dict):
                if 'visual_features' in d:
                    t_vf += len(d.get('visual_features', []))
                elif 'target_attrs' in d:
                    t_vf += len(d['target_attrs'].get('visual_features', []))
        except: pass

    # 统计 log 错误
    err_count, last_lines = 0, []
    if os.path.exists(LOG):
        with open(LOG, encoding='utf-8') as fp:
            for line in fp:
                if '[err]' in line.lower() or 'timeout' in line.lower() or 'Traceback' in line:
                    err_count += 1
                if line.strip(): last_lines.append(line.rstrip())
                if len(last_lines) > 8: last_lines.pop(0)

    return {
        'p_count': len(p), 't_count': len(t),
        'p_ents': p_ents, 'p_rels': p_rels, 't_vf': t_vf,
        'err_count': err_count, 'last_lines': last_lines
    }


def fmt(s):
    if s is None:
        return 'cache_b_v22 不存在'
    return f"""[{datetime.now().strftime('%H:%M:%S')}]
  T1: {s['p_count']}/200 (ents={s['p_ents']}, rels={s['p_rels']}, avg e={s['p_ents']/max(1,s['p_count']):.1f} r={s['p_rels']/max(1,s['p_count']):.1f})
  T2: {s['t_count']}/202 (vf={s['t_vf']}, avg={s['t_vf']/max(1,s['t_count']):.1f})
  错误数: {s['err_count']} (累计)
  最近日志:
""" + '\n'.join(['    ' + l for l in s['last_lines'][-6:]])


# 主循环
print('=' * 60)
print('  v2.2 监控已启动 (按 Ctrl+C 停止)')
print('=' * 60)
print()
last_count = -1
for i in range(3600):  # 最多跑1小时
    s = status()
    if s:
        cur_count = s['p_count'] + s['t_count']
        if cur_count != last_count or i % 6 == 0:  # 有变化或每3分钟
            print(fmt(s))
            print('-' * 60)
            last_count = cur_count
    else:
        if i % 4 == 0:
            print(f'[{datetime.now().strftime("%H:%M:%S")}] 等待 v2.2 启动...')
    time.sleep(30)

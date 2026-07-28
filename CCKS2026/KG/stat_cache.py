import os
print('=== cache_b_v22 文件统计 ===')
files = os.listdir(r'E:\ccks\KG\cache_b_v22')
p_files = [f for f in files if f.startswith('p_') and f.endswith('.json')]
t_files = [f for f in files if f.startswith('t_') and f.endswith('.json')]
other = [f for f in files if not (f.startswith('p_') or f.startswith('t_'))]
print(f'  p_: {len(p_files)}')
print(f'  t_: {len(t_files)}')
print(f'  other: {len(other)}')
print(f'  other samples: {other[:5]}')
print()
print('=== cache_b_v10 文件统计 ===')
files = os.listdir(r'E:\ccks\KG\cache_b_v10')
p_files = [f for f in files if f.startswith('p_') and f.endswith('.json')]
t_files = [f for f in files if f.startswith('t_') and f.endswith('.json')]
print(f'  p_: {len(p_files)}')
print(f'  t_: {len(t_files)}')
print()
print('=== t_ 前 10 ===')
print(sorted(t_files)[:10])

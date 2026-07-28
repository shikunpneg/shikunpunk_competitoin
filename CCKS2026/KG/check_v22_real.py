"""查 cache 里前几个文件 + vf 实际数量"""
import os, json

print('=== cache_b_v22 前 5 个文件 ===')
for f in sorted(os.listdir(r'E:\ccks\KG\cache_b_v22'))[:5]:
    print(' ', f)

print()
print('=== cache_b_v10 前 5 个文件 ===')
for f in sorted(os.listdir(r'E:\ccks\KG\cache_b_v10'))[:5]:
    print(' ', f)

print()
print('=== cache_b_v22 t_ 前 3 条 visual_features ===')
n = 0
for f in sorted(os.listdir(r'E:\ccks\KG\cache_b_v22')):
    if f.startswith('t_') and f.endswith('.json'):
        with open(f'E:\ccks\KG\\cache_b_v22\\{f}', encoding='utf-8') as fp:
            d = json.load(fp)
        print(f'  {f}:')
        print(f'    keys: {list(d.keys())[:5]}')
        if 'visual_features' in d:
            print(f'    visual_features: {len(d["visual_features"])} items')
        elif 'target_attrs' in d:
            ta = d['target_attrs']
            print(f'    target_attrs keys: {list(ta.keys())}')
            if 'visual_features' in ta:
                print(f'    target_attrs.visual_features: {len(ta["visual_features"])} items')
        n += 1
        if n >= 3: break

print()
print('=== cache_b_v10 t_ 前 3 条 visual_features ===')
n = 0
for f in sorted(os.listdir(r'E:\ccks\KG\cache_b_v10')):
    if f.startswith('t_') and f.endswith('.json'):
        with open(f'E:\ccks\KG\\cache_b_v10\\{f}', encoding='utf-8') as fp:
            d = json.load(fp)
        print(f'  {f}:')
        print(f'    keys: {list(d.keys())[:5]}')
        if 'visual_features' in d:
            print(f'    visual_features: {len(d["visual_features"])} items')
        elif 'target_attrs' in d:
            ta = d['target_attrs']
            print(f'    target_attrs keys: {list(ta.keys())}')
            if 'visual_features' in ta:
                print(f'    target_attrs.visual_features: {len(ta["visual_features"])} items')
        n += 1
        if n >= 3: break

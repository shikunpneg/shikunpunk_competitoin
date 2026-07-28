import os, json
cache = 'cache_b_v22'
if os.path.exists(cache):
    files = os.listdir(cache)
    p = [f for f in files if f.startswith('p_')]
    t = [f for f in files if f.startswith('t_')]
    print(f'p_ files: {len(p)}')
    print(f't_ files: {len(t)}')
    if p:
        with open(f'{cache}/{p[0]}', encoding='utf-8') as f:
            d = json.load(f)
        ents = d.get('entities', [])
        rels = d.get('relations', [])
        print(f'Sample p_ file {p[0]}: ents={len(ents)}, rels={len(rels)}')
        print(f'  first 5 ents: {ents[:5]}')
        print(f'  first 3 rels: {rels[:3]}')
    if t:
        with open(f'{cache}/{t[0]}', encoding='utf-8') as f:
            d = json.load(f)
        if 'visual_features' in d:
            vf = d.get('visual_features', [])
        elif 'target_attrs' in d:
            vf = d['target_attrs'].get('visual_features', [])
        else:
            vf = []
        print(f'Sample t_ file {t[0]}: vf={len(vf)}')
else:
    print('cache_b_v22 NOT EXIST')

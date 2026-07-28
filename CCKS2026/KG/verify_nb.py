import json
nb = json.load(open(r'E:\ccks\KG\CCKS_B榜_v2.0.ipynb', 'r', encoding='utf-8'))
print('valid notebook:', nb.get('nbformat') == 4)
print('cells:', len(nb['cells']))
for i, c in enumerate(nb['cells']):
    src_len = sum(len(s) for s in c.get('source', []))
    ct = c['cell_type']
    print(f'  cell {i+1}: {ct:8s} {src_len:>6d} chars')

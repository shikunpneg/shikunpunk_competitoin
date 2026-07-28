import sys
sys.path.insert(0, 'e:/ccks/KG')
import run_v0.4
print('Module loaded successfully')
print('Functions:', [x for x in dir(run_v0.4) if not x.startswith('_')][:20])

"""测试v0.4两阶段"""
import sys, os, json, importlib.util
sys.path.insert(0, 'e:/ccks/KG')
os.chdir('e:/ccks/KG')
spec = importlib.util.spec_from_file_location('run_v04_mod', 'run_v0.4.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
call_vl_en = m.call_vl_en
call_llm_json = m.call_llm_json
parse_json = m.parse_json

samples = []
with open('dataset/test_a.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line: continue
        s = json.loads(line)
        if 'passage' not in s:
            samples.append(s)
        if len(samples) >= 3: break

for s in samples:
    pid = s['id']
    et = s['type']
    mp = s['media_paths']
    print('=== ' + pid + ' (' + et + ') ===')
    print('  URL:', mp)
    en = call_vl_en(mp, et)
    print('  EN desc:', en[:300])
    if en:
        resp = call_llm_json(en, et)
        print('  LLM resp:', resp[:500])
        attrs = parse_json(resp)
        print('  Parsed attrs keys:', list(attrs.keys()))
        print('  ' + json.dumps(attrs, ensure_ascii=False)[:500])
    print()


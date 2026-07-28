"""v1.2 单条时间测试 - 直接import"""
import sys, json, time
sys.path.insert(0, r'E:\ccks\KG')
import importlib.util
spec = importlib.util.spec_from_file_location("rv12", r"E:\ccks\KG\run_v1.2.py")
v12 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v12)

s = v12.t1_test[5]
pid = s['id']
print(f'Testing: {pid}', flush=True)
passage = s['passage'][:1200]
prompt = v12.T1_PROMPT.format(
    json_example=json.dumps(v12.demo_output, ensure_ascii=False)[:600],
    templates=v12.REL_TEMPLATES,
    passage=passage
)
print(f'Prompt length: {len(prompt)} chars', flush=True)
t0 = time.time()
resp = v12.call_llm(prompt, max_tokens=2200, temperature=0.2)
print(f'LLM time: {time.time()-t0:.1f}s, resp len: {len(resp)}', flush=True)
raw = v12.parse_json(resp)
ents, rels = v12.dedup_t1(raw)
print(f'Parsed: ents={len(ents)} rels={len(rels)}', flush=True)
print('First 5 ents:', ents[:5], flush=True)
print('First 3 rels:', rels[:3], flush=True)

"""v1.2 快速测试 - 1条样本"""
import sys, json, time
sys.path.insert(0, r'E:\ccks\KG')
import run_v1.2 as v12

s = v12.t1_test[5]
pid = s['id']
print(f'Testing: {pid}', flush=True)
passage = s['passage'][:2000]
prompt = v12.T1_PROMPT.format(
    json_example=json.dumps(v12.demo_output, ensure_ascii=False),
    templates=v12.REL_TEMPLATES,
    passage=passage
)
t0 = time.time()
resp = v12.call_llm(prompt, max_tokens=3500, temperature=0.15)
print(f'LLM time: {time.time()-t0:.1f}s, resp len: {len(resp)}', flush=True)
print('First 500 chars:', resp[:500], flush=True)
raw = v12.parse_json(resp)
ents, rels = v12.dedup_t1(raw)
print(f'Parsed: ents={len(ents)} rels={len(rels)}', flush=True)
print('First 5 ents:', ents[:5], flush=True)
print('First 3 rels:', rels[:3], flush=True)

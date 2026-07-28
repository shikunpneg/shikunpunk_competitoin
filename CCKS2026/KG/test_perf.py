import requests, json, time
times = []
prompts = ['请列出3个中国省份', '北京是哪个国家的首都？', '唐代诗人李白写过哪些诗？']
for i, p in enumerate(prompts):
    t0 = time.time()
    r = requests.post('http://localhost:11434/api/generate',
        json={'model':'qwen2.5:3b','prompt':p,'stream':False},
        timeout=60)
    t1 = time.time()
    times.append(t1-t0)
    print(f'Call {i+1}: {t1-t0:.2f}s')
print('Avg:', sum(times)/len(times), 's')
print('Estimated for 200:', sum(times)/len(times)*200/60, 'min')

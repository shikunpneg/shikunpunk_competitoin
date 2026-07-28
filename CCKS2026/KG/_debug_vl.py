"""Debug and run VL v4 on AutoDL"""
import paramiko, time, json

HOST = "region-9.autodl.pro"
PORT = 44329
USER = "root"
PASSWORD = "PoWBI7AzM0o7"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)

# 1. Check env
cmds = [
    ("Transformers", '/root/miniconda3/bin/python3 -c "import transformers;print(transformers.__version__)"'),
    ("Torch", '/root/miniconda3/bin/python3 -c "import torch;print(torch.__version__)"'),
    ("Qwen VL import", '/root/miniconda3/bin/python3 -c "from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor;print(\"import ok\")"'),
]

for name, cmd in cmds:
    stdin, stdout, stderr = client.exec_command(cmd, timeout=30)
    out = stdout.read().decode('utf-8', errors='replace').strip()
    err = stderr.read().decode('utf-8', errors='replace').strip()
    print(f"{name}: {out}")
    if err:
        print(f"  ERR: {err[:200]}")

# 2. Try model loading test
print("\nTesting model loading...")
test_script = """
import torch, os, json
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

MODEL_PATH = "/root/autodl-tmp/models/qwen/Qwen2.5-VL-7B-Instruct"
print(f"Model path exists: {os.path.exists(MODEL_PATH)}")

print("Loading processor...")
processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
print(f"Processor ok. Vision model: {processor.image_processor is not None}")

print("Loading model...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_PATH, torch_dtype=torch.float16,
    device_map="auto", trust_remote_code=True
)
print(f"Model loaded on: {model.device}")
print(f"Model dtype: {model.dtype}")
print(f"GPU memory: {torch.cuda.mem_get_info()}")

# Quick test
from PIL import Image
test_img = Image.new('RGB', (100, 100), color='red')
prompt = "test"
messages = [{"role": "user", "content": [{"type": "image", "image": test_img}, {"type": "text", "text": prompt}]}]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[test_img], padding=True, return_tensors="pt").to(model.device)
print(f"Inputs prepared: {inputs.input_ids.shape}")

with torch.no_grad():
    gen = model.generate(**inputs, max_new_tokens=10, do_sample=False)
print(f"Inference OK: output shape {gen.shape}")
"""

with open('/tmp/test_vl.py', 'w') as f:
    f.write(test_script)

sftp = client.open_sftp()
sftp.put('/tmp/test_vl.py', '/root/autodl-tmp/ccks/test_vl.py')
sftp.close()

stdin, stdout, stderr = client.exec_command(
    'cd /root/autodl-tmp/ccks && /root/miniconda3/bin/python3 test_vl.py 2>&1',
    timeout=120
)
out = stdout.read().decode('utf-8', errors='replace').strip()
print(out)

client.close()

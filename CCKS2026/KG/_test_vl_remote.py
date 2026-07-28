import torch, os
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
print("imports ok")
MODEL_PATH = "/root/autodl-tmp/models/qwen/Qwen2.5-VL-7B-Instruct"
print("Loading processor...")
processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
print("Loading model...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_PATH, torch_dtype=torch.float16,
    device_map="auto", trust_remote_code=True
)
print("Model:", model.device, "params:", model.num_parameters())
print("GPU:", torch.cuda.mem_get_info())
# Quick inference test
from PIL import Image
test_img = Image.new("RGB", (100,100))
prompt = "Describe this"
messages = [{"role": "user", "content": [{"type": "image", "image": test_img}, {"type": "text", "text": prompt}]}]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[test_img], padding=True, return_tensors="pt").to(model.device)
with torch.no_grad():
    gen = model.generate(**inputs, max_new_tokens=10, do_sample=False)
print("Inference OK, output:", gen.shape)

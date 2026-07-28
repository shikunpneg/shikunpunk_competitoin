"""测试Qwen2.5-VL-3B"""
import os
os.environ['HF_HUB_OFFLINE'] = '1'
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from PIL import Image
import requests
from io import BytesIO
import json, re

print('Loading model...')
processor = AutoProcessor.from_pretrained('E:/models/Qwen2.5-VL-3B-Instruct', trust_remote_code=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    'E:/models/Qwen2.5-VL-3B-Instruct',
    torch_dtype=torch.bfloat16,
    device_map='auto',
    trust_remote_code=True
)
print('Loaded. Device:', model.device)

# 测试图片
url = "https://ccks-tianchi.shuwen.com/images/t2_042.png"
print('Downloading:', url)
r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
print('Size:', len(r.content))
image = Image.open(BytesIO(r.content)).convert('RGB')

prompt = """请仔细观察这张中国文物图片。识别文物类别和视觉特征。

请严格按以下JSON格式输出（仅输出JSON，不要任何其他说明文字）：
{
  "artifacts_type": {
    "type_name": "文物类别(中文，从以下选: 陶瓷器/文房用具/书画/雕塑造像/金属器/漆器/家具/玉石器)",
    "sub_type": "具体子类型(中文)"
  },
  "visual_features": [
    {"visual_elements": "视觉类别(中文)", "specific_feature": "具体特征(中文)"},
    ...至少5条
  ]
}"""

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt}
        ]
    }
]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to(model.device)

import time
t0 = time.time()
with torch.no_grad():
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=1500,
        do_sample=False,
        temperature=1.0
    )
print('Time:', time.time() - t0, 's')

generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True)[0]

print('Output:')
print(output_text)

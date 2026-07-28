# ================== Cell 7: 加载 Qwen2.5-VL-7B (任务二) ==================
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from PIL import Image
from io import BytesIO
import requests

MODEL_T2 = "/content/models/Qwen2.5-VL-7B-Instruct"  # 实际路径

print("加载 Qwen2.5-VL-7B-Instruct...")
processor_t2 = AutoProcessor.from_pretrained(MODEL_T2, trust_remote_code=True)

model_t2 = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_T2,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="flash_attention_2",
)
model_t2.eval()
print(f"✓ 任务二模型已加载, 显存: {torch.cuda.memory_allocated()/1024**3:.1f}GB")

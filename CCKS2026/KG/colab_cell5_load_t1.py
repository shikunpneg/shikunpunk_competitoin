# ================== Cell 5: 加载 Qwen2.5-14B (任务一) ==================
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_T1 = "/content/models/Qwen2.5-14B-Instruct"  # 实际路径

print("加载 Qwen2.5-14B-Instruct...")
tokenizer_t1 = AutoTokenizer.from_pretrained(MODEL_T1, trust_remote_code=True)

model_t1 = AutoModelForCausalLM.from_pretrained(
    MODEL_T1,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
    attn_implementation="flash_attention_2",  # A100支持flash attention
)
model_t1.eval()
print(f"✓ 任务一模型已加载, 设备: {model_t1.device}, 显存: {torch.cuda.memory_allocated()/1024**3:.1f}GB")

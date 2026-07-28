"""AutoAWQ 单模式 LLM 接口，用于 CCKS 关系抽取
依赖: transformers==4.38.2, autoawq==0.2.5, torch==2.4.0

用法: from vllm_utils import vllm_text
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AwqConfig

MODEL_PATH = "/root/autodl-tmp/models/qwen/Qwen2.5-14B-Instruct-AWQ"

_model = None
_tokenizer = None


def _ensure_model():
    global _model, _tokenizer
    if _model is not None:
        return

    print("[vllm_utils] 加载 AutoAWQ 模型...", flush=True)
    quant_config = AwqConfig(bits=4)

    _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if _tokenizer.pad_token_id is None:
        _tokenizer.pad_token_id = _tokenizer.eos_token_id

    _model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
    )
    _model.eval()
    print(f"[vllm_utils] 加载完成, device={_model.device}", flush=True)


def vllm_text(prompt, temperature=0.1, max_tokens=3000):
    """文本生成接口（AutoAWQ 后端）
    
    Args:
        prompt: 用户输入文本
        temperature: 采样温度 (默认 0.1)
        max_tokens: 最大生成 token 数 (默认 3000)
    """
    _ensure_model()

    messages = [{"role": "user", "content": prompt}]
    text = _tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = _tokenizer(text, return_tensors="pt").to(_model.device)

    with torch.no_grad():
        outputs = _model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            pad_token_id=_tokenizer.pad_token_id,
        )

    result = _tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return result.strip()

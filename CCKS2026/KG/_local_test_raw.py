"""快速测试 Qwen2.5-7B-Instruct 的原始输出"""
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "/root/autodl-tmp/models/qwen/Qwen2.5-7B-Instruct/"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
)

passage = "宏村位于安徽省黄山市黟县，是徽派建筑的代表，被誉为'画中的村庄'。村中保存完好的明清古建筑有137栋，其中承志堂最为著名。月沼是宏村的中心水景，四周环绕着古建筑群。"

prompt = f"""你是一位文旅领域实体关系抽取专家。请从以下段落中提取所有实体及它们之间的关系。

段落：
{passage}

要求：
1. 实体必须是段落中出现的具体名词
2. 尽可能提取所有实体（越多越好）
3. 关系是实体之间的语义关联
4. 只输出JSON格式（不要任何其他文字）

{{"entities": ["实体1", "实体2"], "relations": [{{"subject": "实体1", "description": "关系描述", "object": "实体2"}}]}}"""

messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print("PROMPT_LENGTH:", len(text))
print("PROMPT_END:", text[-200:])

inputs = tokenizer(text, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512, do_sample=False)
response = outputs[0][inputs['input_ids'].shape[1]:]
result = tokenizer.decode(response, skip_special_tokens=True)

print("\n=== RAW RESULT ===")
print(result)
print("\n=== CHAR COUNT ===")
print(len(result))
print("\n=== REPR ===")
print(repr(result[:500]))

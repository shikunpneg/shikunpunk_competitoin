"""诊断 Qwen2.5 聊天模板"""
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("/root/autodl-tmp/models/qwen/Qwen2.5-7B-Instruct/", trust_remote_code=True)

# Case 1: System + User
messages1 = [
    {"role": "system", "content": "你是一位专家。只输出JSON。"},
    {"role": "user", "content": "从段落中提取实体。段落：宏村是徽派建筑。"},
]
text1 = tokenizer.apply_chat_template(messages1, tokenize=False, add_generation_prompt=True)
print("=== System + User ===")
print(text1)
print()

# Case 2: User only
messages2 = [
    {"role": "user", "content": "你是一位专家。从段落中提取实体。只输出JSON。\n\n段落：宏村是徽派建筑。\n\n输出格式：{\"entities\": []}"},
]
text2 = tokenizer.apply_chat_template(messages2, tokenize=False, add_generation_prompt=True)
print("=== User only ===")
print(text2)
print()

# Case 3: Template
print("=== Chat Template ===")
print(tokenizer.chat_template[:500] if tokenizer.chat_template else "None")

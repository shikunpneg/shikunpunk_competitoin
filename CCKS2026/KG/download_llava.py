import os
os.environ['HF_ENDPOINT'] = 'https://huggingface.co'

from huggingface_hub import snapshot_download

model_name = "liuhaotian/LLaVA-7B-v1.5"
local_dir = "./models/llava-7b-v1.5"

os.makedirs(local_dir, exist_ok=True)

print(f"Downloading {model_name} to {local_dir}...")
try:
    snapshot_download(
        repo_id=model_name,
        local_dir=local_dir,
        local_dir_use_symlinks=False,
        resume_download=True
    )
    print("Download completed!")
except Exception as e:
    print(f"Download failed: {e}")
    print("\nAlternative: Please download the model manually from:")
    print(f"https://huggingface.co/{model_name}")
    print(f"\nAnd place it in: {os.path.abspath(local_dir)}")
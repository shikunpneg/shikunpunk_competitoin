"""Extract SCRIPT_CONTENT from upload_run_vl.py as standalone script"""
import re

with open('upload_run_vl.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Extract SCRIPT_CONTENT
marker = "SCRIPT_CONTENT = r'''"
start = content.find(marker)
if start == -1:
    print("ERROR: cannot find SCRIPT_CONTENT")
    exit(1)
start += len(marker)

# The raw string closes with '''
end = content.find("'''", start)
if end == -1:
    print("ERROR: cannot find end")
    exit(1)

script = content[start:end]
print("Extracted: " + str(len(script)) + " bytes")

# Ensure vl_cache_v2
if "vl_cache_v2" not in script:
    script = script.replace("vl_cache", "vl_cache_v2")
    print("Cache changed to vl_cache_v2")

with open("run_vl_v2_autodl.py", "w", encoding="utf-8") as f:
    f.write(script)

print("Written to run_vl_v2_autodl.py")
print("Has PROMPTS: " + str("PROMPTS" in script))
print("Has post_process_vl: " + str("post_process_vl" in script))

import os
import json

def get_dir_size(path):
    total = 0
    with os.scandir(path) as it:
        for entry in it:
            if entry.is_file():
                total += entry.stat().st_size
            elif entry.is_dir():
                total += get_dir_size(entry.path)
    return total

# Step 1: Check cache size
cache_path = r"C:\Users\KUAI Server 2\.cache\huggingface\hub\models--unsloth--Qwen3-8B-bnb-4bit"
if os.path.exists(cache_path):
    size_bytes = get_dir_size(cache_path)
    print(f"--- Step 1: Cache Size ---")
    print(f"Model cache size: {size_bytes / (1024**3):.2f} GB")
else:
    print("Cache path not found!")

# Step 2: Diagnose row 52 and scan entire dataset
data_path = r"C:\Users\KUAI Server 2\Downloads\4th sem project 2.0\4th sem project\data\finaldata.jsnol"
non_string_outputs = []
row_52_raw = None

print("\n--- Step 2: Dataset Diagnosis ---")
with open(data_path, 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        try:
            data = json.loads(line)
        except Exception as e:
            non_string_outputs.append((i, "JSON_ERROR", str(e)))
            continue
            
        output_val = data.get('output', None)
        
        if i == 51:
            row_52_str = f"Row 52 (index 51): Type={type(output_val).__name__} | Raw={repr(output_val)[:200]}"
        if i == 52:
            row_53_str = f"Row 53 (index 52): Type={type(output_val).__name__} | Raw={repr(output_val)[:200]}"
            
        if not isinstance(output_val, str):
            non_string_outputs.append((i, type(output_val).__name__, output_val))

with open("diagnose_output.txt", "w", encoding="utf-8") as out:
    out.write(f"{row_52_str}\n")
    out.write(f"{row_53_str}\n")
    out.write(f"\nTotal rows where 'output' is NOT a string: {len(non_string_outputs)}\n")
    for idx, typ, val in non_string_outputs[:10]:
        out.write(f"Row {idx+1}: Type={typ} | Raw={repr(val)[:200]}\n")


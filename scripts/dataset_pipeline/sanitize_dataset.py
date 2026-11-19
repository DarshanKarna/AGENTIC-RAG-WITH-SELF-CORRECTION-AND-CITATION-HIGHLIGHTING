import json
import os
import pandas as pd

in_path = r"C:\Users\KUAI Server 2\Downloads\4th sem project 2.0\4th sem project\data\finaldata.jsnol"
out_path = r"C:\Users\KUAI Server 2\Downloads\4th sem project 2.0\4th sem project\data\finaldata.jsonl"

fixed = 0
dropped = 0
kept = 0

with open(in_path, 'r', encoding='utf-8') as fin, open(out_path, 'w', encoding='utf-8') as fout:
    for i, line in enumerate(fin):
        try:
            data = json.loads(line)
        except Exception:
            dropped += 1
            continue
            
        output_val = data.get('output', None)
        
        if not isinstance(output_val, str):
            if isinstance(output_val, dict) and 'output' in output_val and isinstance(output_val['output'], str):
                data['output'] = output_val['output']
                fixed += 1
            else:
                dropped += 1
                continue
                
        fout.write(json.dumps(data, ensure_ascii=False) + "\n")
        kept += 1

print(f"Sanitization complete.")
print(f"Kept: {kept} | Fixed nested JSON: {fixed} | Dropped: {dropped}")

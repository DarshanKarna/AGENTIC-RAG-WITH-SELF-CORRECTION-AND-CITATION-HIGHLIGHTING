import pandas as pd
import json
import os

ext_path = "data/external_nepal_5_law_qa.jsonl"
train_path = "data/train.jsonl"
final_path = "data/finaldata.jsonl"

def count_example_types(path):
    types = {}
    total = 0
    if not os.path.exists(path): return types, total
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                d = json.loads(line)
                t = d.get('example_type', 'unknown')
                types[t] = types.get(t, 0) + 1
                total += 1
            except:
                pass
    return types, total

ext_types, ext_total = count_example_types(ext_path)
train_types, train_total = count_example_types(train_path)
final_types, final_total = count_example_types(final_path)

print("=== External Data ===")
print(f"Total: {ext_total}")
print(ext_types)

print("\n=== Train Data (Qwen3 Gen) ===")
print(f"Total: {train_total}")
print(train_types)

print("\n=== Final Data ===")
print(f"Total: {final_total}")
print(final_types)

# Let's see how finaldata.jsnol was made. We can check the source of each row in final.
qwen_count = 0
ext_count = 0
qwen_refusals = 0
ext_refusals = 0

with open(final_path, 'r', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        # In download_external_data.py, doc_type was hardcoded to "statute"
        # and example_type was copied from metadata, and nli_score is missing
        if 'nli_score' in d:
            qwen_count += 1
            if d.get('example_type') == 'refusal':
                qwen_refusals += 1
        else:
            ext_count += 1
            if d.get('example_type') == 'refusal':
                ext_refusals += 1

print("\n=== Source Breakdown in Final Data ===")
print(f"Qwen3 Gen rows: {qwen_count} (Refusals: {qwen_refusals}, Grounded: {qwen_count - qwen_refusals})")
print(f"External rows: {ext_count} (Refusals: {ext_refusals}, Grounded/Other: {ext_count - ext_refusals})")

print("\n=== Remove index/log rows and rewrite finaldata.jsonl ===")
valid_rows = []
removed_index_log = 0
with open(final_path, 'r', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        if d.get('doc_type') in ['index', 'log']:
            removed_index_log += 1
        else:
            valid_rows.append(d)

with open(final_path, 'w', encoding='utf-8') as f:
    for row in valid_rows:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')

print(f"Removed {removed_index_log} rows with doc_type 'index' or 'log'.")
print(f"New total rows in finaldata.jsonl: {len(valid_rows)}")

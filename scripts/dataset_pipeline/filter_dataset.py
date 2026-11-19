import json
import collections

data_path = r"C:\Users\KUAI Server 2\Downloads\4th sem project 2.0\4th sem project\data\finaldata.jsonl"

all_rows = []
valid_rows = []
failed_count = 0

with open(data_path, 'r', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        all_rows.append(d)

for d in all_rows:
    ex_type = d.get('example_type')
    nli_score = d.get('nli_score')
    
    # 35 rows were retagged to rag_grounded, but if they failed NLI, they drop here.
    if ex_type == 'refusal':
        valid_rows.append(d)
    else:
        # It's rag_grounded or something else. It must meet the NLI bar.
        if nli_score is None or nli_score < 0.85:
            failed_count += 1
        else:
            valid_rows.append(d)

# Write out the filtered dataset
with open(data_path, 'w', encoding='utf-8') as f:
    for row in valid_rows:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')

# Calculate composition
doc_types = collections.Counter()
languages = collections.Counter()
ex_types = collections.Counter()

grounded_count = 0
refusal_count = 0

for d in valid_rows:
    dt = d.get('doc_type', 'unknown')
    lang = d.get('language', 'unknown')
    et = d.get('example_type', 'unknown')
    
    doc_types[dt] += 1
    languages[lang] += 1
    ex_types[et] += 1
    
    if et == 'rag_grounded':
        grounded_count += 1
    elif et == 'refusal':
        refusal_count += 1

with open('filter_output.txt', 'w', encoding='utf-8') as out:
    out.write(f"Total rows failed NLI check (<0.85): {failed_count}\n")
    out.write(f"New total rows in dataset: {len(valid_rows)}\n\n")
    
    out.write("=== Final Composition ===\n")
    out.write("By doc_type:\n")
    for k, v in doc_types.most_common(): out.write(f"  {k}: {v}\n")
    out.write("\nBy language:\n")
    for k, v in languages.most_common(): out.write(f"  {k}: {v}\n")
    out.write("\nBy example_type:\n")
    for k, v in ex_types.most_common(): out.write(f"  {k}: {v}\n")
    
    # Downsampling math
    target_refusals_15 = int(0.15 * grounded_count / 0.85)
    total_size_15 = grounded_count + target_refusals_15

    target_refusals_20 = int(0.20 * grounded_count / 0.80)
    total_size_20 = grounded_count + target_refusals_20
    
    out.write(f"\n--- Refusal Downsampling Options ---\n")
    out.write(f"Current Grounded: {grounded_count}\n")
    out.write(f"Current Refusal: {refusal_count} ({(refusal_count / len(valid_rows) * 100):.1f}%)\n")
    out.write(f"Current Total: {len(valid_rows)}\n")
    out.write(f"\nOption A: 15% Refusals\n")
    out.write(f"  Keep Refusals: {target_refusals_15}\n")
    out.write(f"  New Total Size: {total_size_15}\n")
    out.write(f"\nOption B: 20% Refusals\n")
    out.write(f"  Keep Refusals: {target_refusals_20}\n")
    out.write(f"  New Total Size: {total_size_20}\n")

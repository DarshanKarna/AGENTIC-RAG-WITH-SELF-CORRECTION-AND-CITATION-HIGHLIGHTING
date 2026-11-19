import pandas as pd
import json

data_path = r"C:\Users\KUAI Server 2\Downloads\4th sem project 2.0\4th sem project\data\finaldata.jsonl"
orig_path = r"C:\Users\KUAI Server 2\Downloads\4th sem project 2.0\4th sem project\data\finaldata.jsnol"

df = pd.read_json(data_path, lines=True)

# 1. Stratify filter
df['stratify_col'] = df['doc_type'].astype(str) + "_" + df['language'].astype(str)
counts = df['stratify_col'].value_counts()
dropped_classes = counts[counts == 1]

fixed_examples = []
ins_corrupt_orig = 0
ins_corrupt_new = 0

with open(orig_path, 'r', encoding='utf-8') as f:
    for line in f:
        try:
            d = json.loads(line)
            if isinstance(d.get('instruction'), dict):
                ins_corrupt_orig += 1
            if isinstance(d.get('output'), dict):
                if 'output' in d['output'] and isinstance(d['output']['output'], str):
                    # This was fixed. Get the instruction and the fixed output
                    fixed_examples.append((d.get('instruction'), d['output']['output']))
        except:
            pass

with open(data_path, 'r', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        if isinstance(d.get('instruction'), dict):
            ins_corrupt_new += 1

with open("dataset_report.txt", "w", encoding="utf-8") as out:
    out.write("=== Stratify Filter Drops ===\n")
    out.write(f"Total rows dropped by stratify filter: {dropped_classes.sum()}\n")
    out.write("Dropped combinations:\n")
    out.write(dropped_classes.to_string() + "\n")
    out.write("\nSmall Categories Remaining Count (should not be 0):\n")
    for cat in ['annual_report', 'circular', 'fiscal_policy']:
        cat_df = df[df['doc_type'] == cat]
        remaining = len(cat_df) - len(cat_df[cat_df['stratify_col'].isin(dropped_classes.index)])
        out.write(f"{cat}: {remaining} rows remaining after stratify filter\n")

    out.write("\n=== Dataset Composition Breakdown (8,870 rows) ===\n")
    out.write("By doc_type:\n")
    out.write(df['doc_type'].value_counts().to_string() + "\n")
    out.write("\nBy language:\n")
    out.write(df['language'].value_counts().to_string() + "\n")
    out.write("\nBy example_type:\n")
    out.write(df['example_type'].value_counts().to_string() + "\n")

    out.write("\n=== Flattened Rows & Instruction Corruption ===\n")
    out.write(f"Instruction field dict-corruptions in original file: {ins_corrupt_orig}\n")
    out.write(f"Instruction field dict-corruptions in sanitized file: {ins_corrupt_new}\n")

    out.write("\nExamples of the 7 flattened rows (Instruction and Output):\n")
    for ins, out_val in fixed_examples[:3]:
        out.write(f"Instruction: {repr(ins)[:100]}...\n")
        out.write(f"Output: {repr(out_val)[:100]}...\n")
        out.write("-" * 40 + "\n")

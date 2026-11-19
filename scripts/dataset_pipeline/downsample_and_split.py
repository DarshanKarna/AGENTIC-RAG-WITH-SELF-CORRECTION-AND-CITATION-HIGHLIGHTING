import pandas as pd
import json
import random
from sklearn.model_selection import train_test_split

data_path = "data/finaldata.jsonl"

rows = []
with open(data_path, 'r', encoding='utf-8') as f:
    for line in f:
        rows.append(json.loads(line))

grounded = [r for r in rows if r.get('example_type') == 'rag_grounded']
refusals = [r for r in rows if r.get('example_type') == 'refusal']

# 15% refusals
random.seed(42)
downsampled_refusals = random.sample(refusals, 939)

final_rows = grounded + downsampled_refusals
random.shuffle(final_rows)

print(f"Downsampled dataset to {len(final_rows)} rows.")

# Simulate split
df = pd.DataFrame(final_rows)
df['stratify_col'] = df['doc_type'].astype(str) + "_" + df['language'].astype(str)

counts = df['stratify_col'].value_counts()
valid_classes = counts[counts > 1].index
df = df[df['stratify_col'].isin(valid_classes)]

train_df, val_df = train_test_split(df, test_size=0.1, stratify=df['stratify_col'], random_state=42)

with open("split_report.txt", "w", encoding="utf-8") as out:
    out.write(f"Train size: {len(train_df)}\n")
    out.write(f"Val size: {len(val_df)}\n\n")
    out.write("Train doc_types:\n")
    out.write(train_df['doc_type'].value_counts().to_string() + "\n\n")
    out.write("Val doc_types:\n")
    out.write(val_df['doc_type'].value_counts().to_string() + "\n\n")
    
    # Check if any doc_type is missing in either
    train_types = set(train_df['doc_type'].unique())
    val_types = set(val_df['doc_type'].unique())
    all_types = set(df['doc_type'].unique())
    
    missing_in_train = all_types - train_types
    missing_in_val = all_types - val_types
    
    out.write(f"Missing in Train: {missing_in_train}\n")
    out.write(f"Missing in Val: {missing_in_val}\n")
    
    # Also let's actually apply the downsample to finaldata.jsonl if it's fine
    if not missing_in_val and not missing_in_train:
        out.write("All classes present in both splits.\n")
        with open(data_path, 'w', encoding='utf-8') as f:
            for r in final_rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        out.write("Downsampling successfully applied to finaldata.jsonl.\n")
    else:
        out.write("WARNING: Stratified split failed to preserve all categories. Did NOT overwrite finaldata.jsonl.\n")

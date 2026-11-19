import json

data_path = r"C:\Users\KUAI Server 2\Downloads\4th sem project 2.0\4th sem project\data\finaldata.jsonl"
unknown_rows = []
statute_rows = []
grounded_count = 0
refusal_count = 0

with open(data_path, 'r', encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        ex_type = d.get('example_type')
        if not ex_type or ex_type == 'unknown':
            unknown_rows.append(d)
        elif ex_type == 'rag_grounded':
            grounded_count += 1
        elif ex_type == 'refusal':
            refusal_count += 1
            
        if d.get('doc_type') == 'statute':
            statute_rows.append(d)

with open('investigate2_output.txt', 'w', encoding='utf-8') as out:
    out.write(f"Total Unknown: {len(unknown_rows)}\n")
    for i, row in enumerate(unknown_rows[:3]):
        out.write(f"\nUnknown Example {i+1}:\n")
        out.write(json.dumps(row, ensure_ascii=False, indent=2) + "\n")
        
    out.write(f"\nTotal Statute Rows: {len(statute_rows)}\n")

    target_refusals_15 = int(0.15 * grounded_count / 0.85)
    total_size_15 = grounded_count + target_refusals_15

    target_refusals_20 = int(0.20 * grounded_count / 0.80)
    total_size_20 = grounded_count + target_refusals_20

    out.write(f"\n--- Refusal Downsampling Options ---\n")
    out.write(f"Current Grounded: {grounded_count}\n")
    out.write(f"Current Refusal: {refusal_count} ({(refusal_count / (grounded_count + refusal_count) * 100):.1f}%)\n")
    out.write(f"Current Total (Grounded+Refusal): {grounded_count + refusal_count}\n")
    out.write(f"\nOption A: 15% Refusals\n")
    out.write(f"  Keep Refusals: {target_refusals_15}\n")
    out.write(f"  New Total Size: {total_size_15}\n")
    out.write(f"\nOption B: 20% Refusals\n")
    out.write(f"  Keep Refusals: {target_refusals_20}\n")
    out.write(f"  New Total Size: {total_size_20}\n")

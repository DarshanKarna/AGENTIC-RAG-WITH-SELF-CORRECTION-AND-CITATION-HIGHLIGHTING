import re

def parse_logs(file_path):
    with open(file_path, "r", encoding="utf-16le", errors="ignore") as f:
        content = f.read()
    
    # Split by query
    queries = re.split(r'--- Processing Query \d+/\d+: "(.*?)" ---', content)[1:]
    
    results = {}
    for i in range(0, len(queries), 2):
        query_text = queries[i]
        query_log = queries[i+1]
        
        # Extract Baseline draft
        baseline_match = re.search(r'\[GENERATOR\] Draft Generated:\n"(.*?)"\n\n\[GENERATOR\] Baseline draft captured', query_log, re.DOTALL)
        baseline = baseline_match.group(1).strip() if baseline_match else "N/A"
        
        # Extract Final Corrected Draft (last generation in the log block)
        drafts = re.findall(r'\[GENERATOR\] Draft Generated:\n"(.*?)"', query_log, re.DOTALL)
        final_draft = drafts[-1].strip() if drafts else "N/A"
        
        results[query_text] = {
            "baseline": baseline,
            "final": final_draft
        }
    return results

legal_results = parse_logs("eval_qwen_legal.txt")
qwen3_results = parse_logs("eval_qwen3.txt")

with open("comparison_summary.md", "w", encoding="utf-8") as f:
    f.write("# Model Comparison (First 3 Queries)\n\n")
    queries = list(legal_results.keys())[:3]
    for q in queries:
        f.write(f"## Query: {q}\n")
        f.write("### Base Model (qwen3)\n")
        f.write(f"**Baseline Draft:** {qwen3_results.get(q, {}).get('baseline', 'N/A')[:300]}...\n")
        f.write(f"**Final Corrected:** {qwen3_results.get(q, {}).get('final', 'N/A')[:300]}...\n\n")
        
        f.write("### Fine-Tuned Model (qwen-legal)\n")
        f.write(f"**Baseline Draft:** {legal_results.get(q, {}).get('baseline', 'N/A')[:300]}...\n")
        f.write(f"**Final Corrected:** {legal_results.get(q, {}).get('final', 'N/A')[:300]}...\n\n")
        f.write("---\n")
print("Comparison generated!")

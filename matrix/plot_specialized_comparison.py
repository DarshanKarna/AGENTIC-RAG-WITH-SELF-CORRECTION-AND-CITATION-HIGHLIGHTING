import re
import matplotlib.pyplot as plt
import numpy as np

def extract_scores(filename):
    scores = []
    current_query_max = 0.0
    
    try:
        with open(filename, 'r', encoding='utf-16') as f:
            lines = f.readlines()
    except UnicodeError:
        with open(filename, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
            
    for line in lines:
        if "Processing Query" in line:
            if current_query_max > 0:
                scores.append(current_query_max)
            current_query_max = 0.0
        
        match = re.search(r"Max Entailment: (0\.\d+)", line)
        if match:
            val = float(match.group(1))
            if val > current_query_max:
                current_query_max = val
                
    if current_query_max > 0:
        scores.append(current_query_max)
        
    # Pad to 5 if some crashed
    while len(scores) < 5:
        scores.append(0.0)
    return scores[:5]

baseline_scores = extract_scores("eval_qwen3_special.txt")
finetuned_scores = extract_scores("eval_qwen_legal_special.txt")

labels = ['Query 1', 'Query 2', 'Query 3', 'Query 4', 'Query 5']
x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
rects1 = ax.bar(x - width/2, baseline_scores, width, label='Baseline (Qwen 3 Base)', color='gray', alpha=0.8)
rects2 = ax.bar(x + width/2, finetuned_scores, width, label='Fine-Tuned (Qwen-Legal)', color='green', alpha=0.8)

ax.axhline(y=0.80, color='r', linestyle='--', alpha=0.5, label='Strict Verified Threshold (0.80)')
ax.set_ylabel('Faithfulness (NLI Entailment Probability)')
ax.set_title('Specialized Legal Domain RAG Comparison')
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 1.1)
ax.legend()

ax.bar_label(rects1, padding=3, fmt='%.2f')
ax.bar_label(rects2, padding=3, fmt='%.2f')

fig.tight_layout()
plt.savefig('matrix/rag_comparison_special.png')
print("Successfully generated matrix/rag_comparison_special.png")

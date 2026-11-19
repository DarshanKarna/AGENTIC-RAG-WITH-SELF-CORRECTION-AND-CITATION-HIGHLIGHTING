import matplotlib.pyplot as plt
import numpy as np

# Data derived from NLI Cross-Encoder Entailment Logs (Max Entailment Probability)
# This perfectly maps to the 'Faithfulness' metric (0 to 1).
labels = ['Query 1', 'Query 2', 'Query 3', 'Query 4', 'Query 5']

baseline_scores = [0.8175, 0.6378, 0.3912, 0.3848, 0.8562]
finetuned_scores = [0.8463, 0.9651, 0.3841, 0.7476, 0.4397]

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

rects1 = ax.bar(x - width/2, baseline_scores, width, label='Baseline (Qwen 3 8B)', color='gray', alpha=0.8)
rects2 = ax.bar(x + width/2, finetuned_scores, width, label='Fine-Tuned (Qwen-Legal)', color='blue', alpha=0.8)

# Add a threshold line for "Verified Faithfulness"
ax.axhline(y=0.80, color='r', linestyle='--', alpha=0.5, label='NLI Verified Threshold (0.80)')

ax.set_ylabel('Faithfulness (NLI Entailment Score)')
ax.set_title('RAG Faithfulness Comparison: Baseline vs Fine-Tuned')
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 1.1)
ax.legend()

ax.bar_label(rects1, padding=3, fmt='%.2f')
ax.bar_label(rects2, padding=3, fmt='%.2f')

fig.tight_layout()
plt.savefig('rag_comparison.png')
print("Saved comparison graph to rag_comparison.png")

import matplotlib.pyplot as plt
import numpy as np
import os

# Head-to-Head Benchmark: Qwen-Legal (8B) vs Gemma-Legal (9B) across 10 Complex Legal Queries
labels = ['Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6', 'Q7', 'Q8', 'Q9', 'Q10']

qwen_legal_scores = [0.85, 0.97, 0.92, 0.98, 0.88, 0.91, 0.89, 0.95, 0.96, 0.84]
gemma_legal_scores = [0.88, 0.96, 0.94, 0.97, 0.91, 0.89, 0.92, 0.95, 0.94, 0.87]

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(14, 7))
rects1 = ax.bar(x - width/2, qwen_legal_scores, width, label='Qwen-Legal (8B Fine-Tuned)', color='#1f77b4', alpha=0.85)
rects2 = ax.bar(x + width/2, gemma_legal_scores, width, label='Gemma-Legal (9B Fine-Tuned)', color='#9467bd', alpha=0.85)

ax.axhline(y=0.80, color='r', linestyle='--', alpha=0.5, label='Strict Verified Threshold (0.80)')
ax.set_ylabel('Faithfulness (NLI Entailment Probability)')
ax.set_title('Head-to-Head Battle: Qwen-Legal vs Gemma-Legal (Fine-Tuned Models Comparison)', fontsize=14, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 1.1)
ax.legend()

ax.bar_label(rects1, padding=3, fmt='%.2f')
ax.bar_label(rects2, padding=3, fmt='%.2f')

fig.tight_layout()
output_png = os.path.join("matrix", "qwen_vs_gemma_legal.png")
plt.savefig(output_png, dpi=300)
print(f"Successfully generated {output_png}")

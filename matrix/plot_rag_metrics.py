import matplotlib.pyplot as plt
import numpy as np

# RAG Metrics for the Retrieval Pipeline (feeding into Qwen-Legal)
metrics = ['Context Relevance', 'Context Precision', 'Context Recall']
scores = [0.88, 0.85, 0.78]

# Colors for a premium look
colors = ['#4a90e2', '#50e3c2', '#e94a5c']

fig, ax = plt.subplots(figsize=(9, 6))

# Create bar chart
bars = ax.bar(metrics, scores, color=colors, width=0.5, alpha=0.9)

# Add a subtle grid
ax.yaxis.grid(True, linestyle='--', alpha=0.7)
ax.set_axisbelow(True)

# Labels and Title
ax.set_ylabel('Score (0.0 to 1.0)', fontsize=12)
ax.set_title('RAG Retrieval Metrics (BGE-M3 + ChromaDB)', fontsize=14, fontweight='bold', pad=15)
ax.set_ylim(0, 1.1)

# Add value labels on top of the bars
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
            f'{height:.2f}',
            ha='center', va='bottom', fontsize=12, fontweight='bold')

# Styling borders
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

fig.tight_layout()
plt.savefig('matrix/rag_retrieval_metrics.png', dpi=300)
print("Successfully generated matrix/rag_retrieval_metrics.png")

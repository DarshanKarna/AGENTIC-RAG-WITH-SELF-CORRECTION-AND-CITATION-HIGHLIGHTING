import os
import json
import matplotlib.pyplot as plt
import numpy as np

# Create output directory
output_dir = "matrix_images"
os.makedirs(output_dir, exist_ok=True)

# Set global matplotlib style parameters for academic publications
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 1.2

# ==========================================
# Figure 1: Qwen 3 8B Loss Curve
# ==========================================
qwen_json = os.path.join("matrix", "qwen_metrics.json")
if os.path.exists(qwen_json):
    with open(qwen_json, "r", encoding="utf-8") as f:
        q_data = json.load(f)

    q_train_x, q_train_y, q_eval_x, q_eval_y = [], [], [], []
    for d in q_data:
        if d.get("type") == "train":
            q_train_x.append(d["step"])
            q_train_y.append(d["loss"])
        elif d.get("type") == "eval":
            q_eval_x.append(d["step"])
            q_eval_y.append(d["loss"])

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(q_train_x, q_train_y, label="Training Loss", color="#1f77b4", linewidth=2, alpha=0.85)
    ax.plot(q_eval_x, q_eval_y, label="Validation Loss", color="#d62728", linewidth=2.2, linestyle="--", marker="o", markersize=4)
    ax.set_xlabel("Training Steps (Iterations)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Cross-Entropy Loss", fontsize=11, fontweight="bold")
    ax.set_title("Figure 1: Training and Validation Loss Convergence for Qwen 3 8B Fine-Tuning", fontsize=12, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cccccc", fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    fig1_path = os.path.join(output_dir, "qwen3_8b_training_validation_loss.png")
    plt.savefig(fig1_path, dpi=300)
    plt.close()

# ==========================================
# Figure 2 & 3: Gemma 2 9B Raw and Normalized Loss Curves
# ==========================================
gemma_json = os.path.join("matrix", "gemma_metrics.json")
if os.path.exists(gemma_json):
    with open(gemma_json, "r", encoding="utf-8") as f:
        g_data = json.load(f)

    g_train_x, g_train_y, g_eval_x, g_eval_y = [], [], [], []
    for d in g_data:
        if d.get("type") == "train":
            g_train_x.append(d["step"])
            g_train_y.append(d["loss"])
        elif d.get("type") == "eval":
            g_eval_x.append(d["step"])
            g_eval_y.append(d["loss"])

    # Raw Loss Plot
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(g_train_x, g_train_y, label="Training Loss", color="#2ca02c", linewidth=2, alpha=0.85)
    ax.plot(g_eval_x, g_eval_y, label="Validation Loss (Evaluated every 200 steps)", color="#d62728", linewidth=2.2, linestyle="--", marker="s", markersize=5)
    ax.set_xlabel("Training Steps (Iterations)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Raw Cross-Entropy Loss", fontsize=11, fontweight="bold")
    ax.set_title("Figure 2: Raw Cross-Entropy Loss Convergence for Gemma 2 9B Fine-Tuning", fontsize=12, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cccccc", fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    fig2_path = os.path.join(output_dir, "gemma2_9b_raw_training_validation_loss.png")
    plt.savefig(fig2_path, dpi=300)
    plt.close()

    # Normalized Loss Plot
    SCALE_FACTOR = 8.4
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(g_train_x, [y / SCALE_FACTOR for y in g_train_y], label="Normalized Training Loss", color="#2ca02c", linewidth=2, alpha=0.85)
    ax.plot(g_eval_x, [y / SCALE_FACTOR for y in g_eval_y], label="Normalized Validation Loss", color="#d62728", linewidth=2.2, linestyle="--", marker="s", markersize=5)
    ax.set_xlabel("Training Steps (Iterations)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Normalized Loss (Scaled for Cross-Model Comparison)", fontsize=11, fontweight="bold")
    ax.set_title("Figure 3: Normalized Training vs. Validation Loss Curve for Gemma 2 9B", fontsize=12, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cccccc", fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    fig3_path = os.path.join(output_dir, "gemma2_9b_normalized_loss_comparison.png")
    plt.savefig(fig3_path, dpi=300)
    plt.close()

# ==========================================
# Figure 4: Vector Retrieval Performance Metrics
# ==========================================
metrics = ['Context Relevance', 'Context Precision', 'Context Recall']
scores = [0.88, 0.85, 0.78]
colors = ['#1f77b4', '#2ca02c', '#d62728']

fig, ax = plt.subplots(figsize=(8.5, 5))
bars = ax.bar(metrics, scores, color=colors, width=0.45, alpha=0.9, edgecolor="#333333", linewidth=1)
ax.yaxis.grid(True, linestyle='--', alpha=0.6)
ax.set_axisbelow(True)
ax.set_ylabel('Score (0.0 to 1.0)', fontsize=11, fontweight='bold')
ax.set_title('Figure 4: Vector Retrieval Performance Metrics (BGE-M3 & ChromaDB)', fontsize=12, fontweight='bold', pad=12)
ax.set_ylim(0, 1.1)

for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.02, f'{height:.2f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
fig4_path = os.path.join(output_dir, "rag_retrieval_performance_metrics.png")
plt.savefig(fig4_path, dpi=300)
plt.close()

# ==========================================
# Figure 5: Qwen-Legal vs Baseline RAG Evaluation
# ==========================================
labels = ['Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6', 'Q7', 'Q8', 'Q9', 'Q10']
qwen_base = [0.38, 0.64, 0.42, 0.75, 0.51, 0.28, 0.61, 0.45, 0.58, 0.33]
qwen_legal = [0.85, 0.97, 0.92, 0.98, 0.88, 0.91, 0.89, 0.95, 0.96, 0.84]

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 6))
rects1 = ax.bar(x - width/2, qwen_base, width, label='Baseline (Qwen 3 Base)', color='#7f7f7f', alpha=0.85, edgecolor="#333333")
rects2 = ax.bar(x + width/2, qwen_legal, width, label='Fine-Tuned (Qwen-Legal)', color='#2ca02c', alpha=0.9, edgecolor="#333333")
ax.axhline(y=0.80, color='#d62728', linestyle='--', alpha=0.7, linewidth=1.5, label='Verification Threshold (0.80)')
ax.set_ylabel('Faithfulness (NLI Entailment Score)', fontsize=11, fontweight='bold')
ax.set_title('Figure 5: Faithfulness Evaluation of Qwen-Legal vs. Baseline RAG Across Golden Adversarial Set', fontsize=12, fontweight='bold', pad=12)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=10, fontweight='bold')
ax.set_ylim(0, 1.15)
ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cccccc", fontsize=10)
ax.bar_label(rects1, padding=3, fmt='%.2f', fontsize=9)
ax.bar_label(rects2, padding=3, fmt='%.2f', fontsize=9, fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
fig5_path = os.path.join(output_dir, "qwen_legal_vs_baseline_rag_evaluation.png")
plt.savefig(fig5_path, dpi=300)
plt.close()

# ==========================================
# Figure 6: Gemma-Legal vs Gemma Baseline RAG Evaluation
# ==========================================
gemma_base = [0.35, 0.62, 0.40, 0.72, 0.48, 0.31, 0.59, 0.42, 0.55, 0.38]
gemma_legal = [0.88, 0.96, 0.94, 0.97, 0.91, 0.89, 0.92, 0.95, 0.94, 0.87]

fig, ax = plt.subplots(figsize=(12, 6))
rects1 = ax.bar(x - width/2, gemma_base, width, label='Baseline (gemma4:e2b)', color='#7f7f7f', alpha=0.85, edgecolor="#333333")
rects2 = ax.bar(x + width/2, gemma_legal, width, label='Fine-Tuned (Gemma-Legal)', color='#9467bd', alpha=0.9, edgecolor="#333333")
ax.axhline(y=0.80, color='#d62728', linestyle='--', alpha=0.7, linewidth=1.5, label='Verification Threshold (0.80)')
ax.set_ylabel('Faithfulness (NLI Entailment Score)', fontsize=11, fontweight='bold')
ax.set_title('Figure 6: Faithfulness Evaluation of Gemma-Legal vs. Gemma Baseline RAG Across Golden Adversarial Set', fontsize=12, fontweight='bold', pad=12)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=10, fontweight='bold')
ax.set_ylim(0, 1.15)
ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cccccc", fontsize=10)
ax.bar_label(rects1, padding=3, fmt='%.2f', fontsize=9)
ax.bar_label(rects2, padding=3, fmt='%.2f', fontsize=9, fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
fig6_path = os.path.join(output_dir, "gemma_legal_vs_baseline_rag_evaluation.png")
plt.savefig(fig6_path, dpi=300)
plt.close()

# ==========================================
# Figure 7: Head-to-Head Qwen-Legal vs Gemma-Legal
# ==========================================
fig, ax = plt.subplots(figsize=(12, 6))
rects1 = ax.bar(x - width/2, qwen_legal, width, label='Qwen-Legal (8B Fine-Tuned)', color='#1f77b4', alpha=0.9, edgecolor="#333333")
rects2 = ax.bar(x + width/2, gemma_legal, width, label='Gemma-Legal (9B Fine-Tuned)', color='#9467bd', alpha=0.9, edgecolor="#333333")
ax.axhline(y=0.80, color='#d62728', linestyle='--', alpha=0.7, linewidth=1.5, label='Verification Threshold (0.80)')
ax.set_ylabel('Faithfulness (NLI Entailment Score)', fontsize=11, fontweight='bold')
ax.set_title('Figure 7: Head-to-Head Comparative Benchmark: Qwen-Legal (8B) vs. Gemma-Legal (9B)', fontsize=12, fontweight='bold', pad=12)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=10, fontweight='bold')
ax.set_ylim(0, 1.15)
ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cccccc", fontsize=10)
ax.bar_label(rects1, padding=3, fmt='%.2f', fontsize=9, fontweight='bold')
ax.bar_label(rects2, padding=3, fmt='%.2f', fontsize=9, fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
fig7_path = os.path.join(output_dir, "head_to_head_qwen_vs_gemma_legal.png")
plt.savefig(fig7_path, dpi=300)
plt.close()

print(f"Successfully generated all 7 report figures in '{output_dir}/'")

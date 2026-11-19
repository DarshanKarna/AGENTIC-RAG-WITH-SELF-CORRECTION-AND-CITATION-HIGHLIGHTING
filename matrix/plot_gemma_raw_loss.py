import json
import matplotlib.pyplot as plt
import os

metrics_path = os.path.join("matrix", "gemma_metrics.json")
with open(metrics_path, "r", encoding="utf-8") as f:
    data = json.load(f)

train_steps = []
train_losses = []
eval_steps = []
eval_losses = []

for entry in data:
    if entry.get("type") == "train":
        train_steps.append(entry["step"])
        train_losses.append(entry["loss"])
    elif entry.get("type") == "eval":
        eval_steps.append(entry["step"])
        eval_losses.append(entry["loss"])

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(train_steps, train_losses, label="Raw Training Loss", color="#2ca02c", linewidth=2, alpha=0.85)
ax.plot(eval_steps, eval_losses, label="Raw Validation Loss (Evaluated every 200 steps)", color="#d62728", linewidth=2.5, linestyle="--", marker="s", markersize=5)

ax.set_xlabel("Step / Iteration", fontsize=12, fontweight="bold")
ax.set_ylabel("Raw Cross-Entropy Loss", fontsize=12, fontweight="bold")
ax.set_title("Gemma-Legal Fine-Tuning: Raw Un-Normalized Loss Curve", fontsize=14, fontweight="bold", pad=15)

ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(fontsize=11)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()

output_png = os.path.join("matrix", "gemma_raw_loss_curve.png")
plt.savefig(output_png, dpi=300)
print(f"Successfully generated {output_png}")

import json
import os
import matplotlib.pyplot as plt

def load_metrics(filepath):
    if not os.path.exists(filepath):
        return []
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)

def plot_comparison():
    qwen_metrics = load_metrics("qwen_metrics.json")
    gemma_metrics = load_metrics("gemma_metrics.json")

    plt.figure(figsize=(12, 7))

    if qwen_metrics:
        q_train_steps = [m["step"] for m in qwen_metrics if m["type"] == "train"]
        q_train_loss = [m["loss"] for m in qwen_metrics if m["type"] == "train"]
        q_eval_steps = [m["step"] for m in qwen_metrics if m["type"] == "eval"]
        q_eval_loss = [m["loss"] for m in qwen_metrics if m["type"] == "eval"]

        plt.plot(q_train_steps, q_train_loss, label='Qwen2.5-8B Training Loss', alpha=0.4, color='blue')
        plt.plot(q_eval_steps, q_eval_loss, label='Qwen2.5-8B Validation Loss', marker='o', linestyle='-', color='blue', linewidth=2)

    if gemma_metrics:
        g_train_steps = [m["step"] for m in gemma_metrics if m["type"] == "train"]
        g_train_loss = [m["loss"] for m in gemma_metrics if m["type"] == "train"]
        g_eval_steps = [m["step"] for m in gemma_metrics if m["type"] == "eval"]
        g_eval_loss = [m["loss"] for m in gemma_metrics if m["type"] == "eval"]

        plt.plot(g_train_steps, g_train_loss, label='Gemma-2-9B Training Loss', alpha=0.4, color='green')
        plt.plot(g_eval_steps, g_eval_loss, label='Gemma-2-9B Validation Loss', marker='s', linestyle='-', color='green', linewidth=2)

    plt.title('Training and Validation Loss Comparison')
    plt.xlabel('Training Steps')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()

    output_image = "comparative_metrics.png"
    plt.savefig(output_image)
    print(f"Plot saved to {output_image}")

if __name__ == "__main__":
    plot_comparison()

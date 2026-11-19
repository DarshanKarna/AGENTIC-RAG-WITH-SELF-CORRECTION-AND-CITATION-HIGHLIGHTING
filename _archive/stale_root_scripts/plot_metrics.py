import re
import ast
import matplotlib.pyplot as plt

log_file = r"C:\Users\KUAI Server 2\.gemini\antigravity-ide\brain\f81926a1-316d-4c14-ba05-dc0353c1c270\.system_generated\tasks\task-3719.log"
output_image = r"C:\Users\KUAI Server 2\.gemini\antigravity-ide\brain\f81926a1-316d-4c14-ba05-dc0353c1c270\training_validation_loss.png"

train_steps = []
train_loss = []
eval_steps = []
eval_loss = []

# Total steps is 2115. We can estimate step from epoch.
# 1 epoch = 705 steps. 
# Step = epoch * 705

with open(log_file, "r", encoding="utf-8") as f:
    for line in f:
        # Match dict-like string
        match = re.search(r"\{'loss':.*?\}|\{'eval_loss':.*?\}", line)
        if match:
            try:
                data = ast.literal_eval(match.group(0))
                epoch = float(data.get("epoch", 0))
                step = epoch * 705
                
                if "loss" in data:
                    train_steps.append(step)
                    train_loss.append(float(data["loss"]))
                elif "eval_loss" in data:
                    eval_steps.append(step)
                    eval_loss.append(float(data["eval_loss"]))
            except Exception as e:
                pass

plt.figure(figsize=(10, 6))
plt.plot(train_steps, train_loss, label='Training Loss', alpha=0.7, color='blue')
plt.plot(eval_steps, eval_loss, label='Validation Loss', marker='o', linestyle='-', color='orange', linewidth=2)

plt.title('Training and Validation Loss Over Steps')
plt.xlabel('Training Steps')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()

plt.savefig(output_image)
print(f"Plot saved to {output_image}")

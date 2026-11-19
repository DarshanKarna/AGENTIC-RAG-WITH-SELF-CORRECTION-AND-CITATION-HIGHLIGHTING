import re
import ast
import json
import os

log_file = r"C:\Users\KUAI Server 2\.gemini\antigravity-ide\brain\f81926a1-316d-4c14-ba05-dc0353c1c270\.system_generated\tasks\task-3719.log"
output_file = r"qwen_metrics.json"

metrics = []

if os.path.exists(log_file):
    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            match = re.search(r"\{'loss':.*?\}|\{'eval_loss':.*?\}", line)
            if match:
                try:
                    data = ast.literal_eval(match.group(0))
                    epoch = float(data.get("epoch", 0))
                    step = int(epoch * 705)
                    
                    if "loss" in data:
                        metrics.append({
                            "model": "qwen2.5-8b",
                            "step": step,
                            "type": "train",
                            "loss": float(data["loss"])
                        })
                    elif "eval_loss" in data:
                        metrics.append({
                            "model": "qwen2.5-8b",
                            "step": step,
                            "type": "eval",
                            "loss": float(data["eval_loss"])
                        })
                except Exception as e:
                    pass

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    print(f"Extracted {len(metrics)} metric points to {output_file}")
else:
    print(f"Error: {log_file} not found.")

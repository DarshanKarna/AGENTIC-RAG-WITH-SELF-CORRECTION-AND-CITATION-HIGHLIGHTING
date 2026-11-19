import os
import json
import matplotlib.pyplot as plt
import numpy as np

def load_metrics(model_name):
    # sanitize model name for filename
    file_name = f"{model_name.replace(':', '_')}_eval.json"
    file_path = os.path.join(os.path.dirname(__file__), file_name)
    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            return json.load(f)
    else:
        print(f"Warning: {file_path} not found.")
        return {
            "baseline_faithfulness": 0.0,
            "corrected_faithfulness": 0.0,
            "baseline_answer_relevance": 0.0,
            "corrected_answer_relevance": 0.0
        }

def plot_head_to_head(model1, model2, title, filename):
    m1_data = load_metrics(model1)
    m2_data = load_metrics(model2)
    
    labels = ['Baseline Faith', 'Corrected Faith', 'Baseline Relev', 'Corrected Relev']
    m1_values = [
        m1_data['baseline_faithfulness'],
        m1_data['corrected_faithfulness'],
        m1_data['baseline_answer_relevance'],
        m1_data['corrected_answer_relevance']
    ]
    m2_values = [
        m2_data['baseline_faithfulness'],
        m2_data['corrected_faithfulness'],
        m2_data['baseline_answer_relevance'],
        m2_data['corrected_answer_relevance']
    ]
    
    x = np.arange(len(labels))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, m1_values, width, label=model1, color='#1f77b4')
    rects2 = ax.bar(x + width/2, m2_values, width, label=model2, color='#ff7f0e')
    
    ax.set_ylabel('Scores')
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.1)
    ax.legend(loc='upper right')
    
    ax.bar_label(rects1, fmt='%.3f', padding=3)
    ax.bar_label(rects2, fmt='%.3f', padding=3)
    
    fig.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), filename), dpi=300)
    plt.close()
    print(f"Generated {filename}")

if __name__ == "__main__":
    # Comparisons requested:
    # 1. gemma2-legal vs qwen-legal
    plot_head_to_head("gemma2-legal", "qwen-legal", 
                      "Gemma2 Legal vs Qwen Legal", 
                      "gemma2_vs_qwen_legal.png")
    
    # 2. gemma2-legal vs gemma4
    plot_head_to_head("gemma2-legal", "gemma4:e2b", 
                      "Gemma2 Legal vs Gemma 4", 
                      "gemma2_vs_gemma4.png")
    
    # 3. qwen-legal vs qwen3
    plot_head_to_head("qwen-legal", "qwen3:latest", 
                      "Qwen Legal vs Qwen 3", 
                      "qwen_legal_vs_qwen3.png")
    
    # 4. qwen3 vs gemma4
    plot_head_to_head("qwen3:latest", "gemma4:e2b", 
                      "Qwen 3 vs Gemma 4", 
                      "qwen3_vs_gemma4.png")

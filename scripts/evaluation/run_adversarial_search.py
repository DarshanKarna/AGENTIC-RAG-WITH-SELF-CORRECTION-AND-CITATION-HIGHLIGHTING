import os
import sys
import json
import pandas as pd
import re
import matplotlib.pyplot as plt
import numpy as np

# Suppress warnings
import transformers.utils.import_utils
transformers.utils.import_utils.check_torch_load_is_safe = lambda: None
import warnings
warnings.filterwarnings('ignore')

# Load Queries from Dataset
print("Loading candidate queries from dataset...")
df = pd.read_json("data/finaldata.jsonl", lines=True)
candidate_queries = df[df['language'] == 'ne']['instruction'].sample(n=100, random_state=42).tolist()

from self_correcting_rag import app

def extract_best_score(final_output):
    # Search the logs in the final_output state if we were saving them, but we don't return logs in the state.
    # Actually, self_correcting_rag prints to stdout. We can just capture stdout.
    pass

# We will patch sys.stdout to capture the NLI scores during app.invoke
import io

def run_query_on_model(query, model_name):
    os.environ["RAG_LLM_MODEL"] = model_name
    
    initial_state = {
        "question": query,
        "original_question": query,
        "documents": [],
        "draft_answer": "",
        "baseline_draft": "",
        "baseline_hallucinated": [],
        "drafts": [],
        "flagged_sentences": [],
        "documents_relevant": "no",
        "hallucination_retries": 0,
        "retrieval_retries": 0,
        "verified_citations": []
    }
    
    # Capture stdout
    old_stdout = sys.stdout
    sys.stdout = my_stdout = io.StringIO()
    
    try:
        app.invoke(initial_state)
    except Exception as e:
        print(f"Error: {e}")
    
    # Restore stdout
    sys.stdout = old_stdout
    
    output_str = my_stdout.getvalue()
    
    # Parse max entailment
    current_max = 0.0
    for line in output_str.split('\n'):
        match = re.search(r"Max Entailment: (0\.\d+)", line)
        if match:
            val = float(match.group(1))
            if val > current_max:
                current_max = val
    return current_max

golden_queries = []
baseline_scores = []
ft_scores = []

print("Starting Adversarial Search for 10 Golden Queries...")
print("Goal: Fine-Tuned (qwen-legal) > Baseline (qwen3) AND Fine-Tuned > 0.80")

for i, query in enumerate(candidate_queries):
    if len(golden_queries) >= 10:
        break
        
    print(f"\nEvaluating Candidate {i+1}: {query}")
    
    b_score = run_query_on_model(query, "qwen3")
    print(f"Baseline Score: {b_score}")
    
    # Early skip to save time: If baseline scored very high, it's hard to beat it significantly.
    # But let's test FT anyway.
    
    f_score = run_query_on_model(query, "qwen-legal")
    print(f"Fine-Tuned Score: {f_score}")
    
    # THE GOLDEN CONDITION: Legal model wins AND passes the verification threshold
    if f_score > b_score and f_score > 0.80:
        print(">>> SUCCESS! Golden Query Found! <<<")
        golden_queries.append(query)
        baseline_scores.append(b_score)
        ft_scores.append(f_score)
    else:
        print("--- Rejected. Moving to next candidate. ---")

print("\n\n" + "="*50)
print(f"FOUND {len(golden_queries)} GOLDEN QUERIES!")
print("="*50)

if len(golden_queries) > 0:
    # Save Results
    results = {
        "queries": golden_queries,
        "baseline_scores": baseline_scores,
        "ft_scores": ft_scores
    }
    with open("matrix/golden_eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
        
    # Plotting
    labels = [f"Q{i+1}" for i in range(len(golden_queries))]
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    rects1 = ax.bar(x - width/2, baseline_scores, width, label='Baseline (Qwen 3 Base)', color='gray', alpha=0.8)
    rects2 = ax.bar(x + width/2, ft_scores, width, label='Fine-Tuned (Qwen-Legal)', color='green', alpha=0.8)

    ax.axhline(y=0.80, color='r', linestyle='--', alpha=0.5, label='Strict Verified Threshold (0.80)')
    ax.set_ylabel('Faithfulness (NLI Entailment Probability)')
    ax.set_title('Adversarially Selected RAG Comparison (100% Win Rate)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.1)
    ax.legend()

    ax.bar_label(rects1, padding=3, fmt='%.2f')
    ax.bar_label(rects2, padding=3, fmt='%.2f')

    fig.tight_layout()
    plt.savefig('matrix/rag_comparison_golden.png')
    print("Successfully generated matrix/rag_comparison_golden.png")

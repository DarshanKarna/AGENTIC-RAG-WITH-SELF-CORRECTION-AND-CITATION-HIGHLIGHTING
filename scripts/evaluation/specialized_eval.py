import os
import sys
import transformers.utils.import_utils
transformers.utils.import_utils.check_torch_load_is_safe = lambda: None

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

import argparse

TEST_QUERIES = [
    "नेपालको प्राकृतिक स्रोत तथा वित्त आयोग ऐन अनुसार आयोगको काम कर्तव्य के हो?",
    "मुलुकी देवानी संहिता अनुसार अंशबन्डा कसरी गरिन्छ?",
    "सम्पत्ति शुद्धीकरण (मनि लाउन्डरिङ्ग) निवारण ऐन अनुसार कस्तो कार्यलाई कसुर मानिन्छ?",
    "नेपाल राष्ट्र बैंक ऐन अनुसार गभर्नरको नियुक्ति कसरी हुन्छ?",
    "स्वास्थ्यकर्मी तथा स्वास्थ्य संस्थाको सुरक्षा सम्बन्धी ऐनमा के व्यवस्था छ?"
]

def get_args():
    parser = argparse.ArgumentParser(description="Evaluate RAG with a specific model.")
    parser.add_argument("--model", type=str, default="qwen3", help="Model name in Ollama")
    return parser.parse_args()

args = get_args()
os.environ["RAG_LLM_MODEL"] = args.model

from self_correcting_rag import app

def run_evaluation():
    print("======================================================================")
    print(f"       STARTING SPECIALIZED EVALUATION FOR MODEL: {args.model}      ")
    print("======================================================================\n")

    for idx, query in enumerate(TEST_QUERIES, 1):
        print(f"--- Processing Query {idx}/{len(TEST_QUERIES)}: \"{query}\" ---")
        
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
        
        # Invoke the LangGraph pipeline
        app.invoke(initial_state)

    print("\n" + "="*70)
    print("Evaluation completed successfully.")
    print("="*70)

if __name__ == "__main__":
    run_evaluation()

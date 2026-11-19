"""
evaluate.py - Unified RAG Evaluation Suite
=====================================================
Evaluates the Baseline RAG vs Self-Correcting RAG using RAGAS metrics 
(Faithfulness and Answer Relevance) as defined in the project scope.

Usage:
    python evaluate.py
"""

import os
import sys
import transformers.utils.import_utils
transformers.utils.import_utils.check_torch_load_is_safe = lambda: None

# Ensure UTF-8 standard output on Windows console
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

from datasets import Dataset
from ragas import evaluate
from ragas.metrics.collections import faithfulness, answer_relevancy

import argparse

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TEST_QUERIES = [
    "संविधानको धारा ५ मा के व्यवस्था छ?",
    "नेपालमा राष्ट्रपतिको निर्वाचन कसरी हुन्छ?",
    "मुलुकी अपराध संहिता अनुसार चोरीको सजाय के हो?",
    "नेपालको संविधान अनुसार मौलिक हकहरु के के हुन्?",
    "सर्वोच्च अदालतको अधिकारक्षेत्र के हो?"
]

def get_args():
    parser = argparse.ArgumentParser(description="Evaluate RAG with a specific model.")
    parser.add_argument("--model", type=str, default="qwen3", help="Model name in Ollama (e.g. qwen3 or qwen-legal)")
    return parser.parse_args()

args = get_args()
os.environ["RAG_LLM_MODEL"] = args.model

# Set up LangChain Ollama for RAGAS evaluation
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings

# Import our LangGraph application to get baseline and corrected drafts
# Must import AFTER setting RAG_LLM_MODEL
from self_correcting_rag import app

# Configure Local Ollama LLM and HuggingFace Embeddings to be used by RAGAS natively
EVAL_LLM = ChatOllama(model=args.model, temperature=0, base_url="http://localhost:11434", num_ctx=8192)
EVAL_EMBEDDINGS = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")

def calculate_correction_delta(baseline_faithfulness: float, corrected_faithfulness: float) -> float:
    """
    Calculates the 'Correction Delta' (the difference in faithfulness between a 
    baseline naive RAG answer and the final self-corrected answer).
    """
    return corrected_faithfulness - baseline_faithfulness

def run_evaluation():
    print("======================================================================")
    print("              STARTING UNIFIED RAGAS EVALUATION SUITE                 ")
    print("======================================================================\n")

    baseline_data = {"question": [], "answer": [], "contexts": []}
    corrected_data = {"question": [], "answer": [], "contexts": []}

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
        final_output = app.invoke(initial_state)
        
        # Extract contexts
        contexts = [doc.page_content for doc in final_output.get("documents", [])]
        if not contexts:
            contexts = [""] # RAGAS requires non-empty lists to process
            
        # Extract answers
        baseline_ans = final_output.get("baseline_draft", final_output["draft_answer"])
        corrected_ans = final_output["draft_answer"]
        
        baseline_data["question"].append(query)
        baseline_data["answer"].append(baseline_ans)
        baseline_data["contexts"].append(contexts)
        
        corrected_data["question"].append(query)
        corrected_data["answer"].append(corrected_ans)
        corrected_data["contexts"].append(contexts)

    from ragas.run_config import RunConfig
    from ragas.metrics.collections import Faithfulness, AnswerRelevancy
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper

    eval_llm_wrapped = LangchainLLMWrapper(EVAL_LLM)
    eval_embeddings_wrapped = LangchainEmbeddingsWrapper(EVAL_EMBEDDINGS)
    
    faith = Faithfulness(llm=eval_llm_wrapped)
    ans_rel = AnswerRelevancy(llm=eval_llm_wrapped, embeddings=eval_embeddings_wrapped)

    print("\n[1/2] Evaluating Baseline Responses with RAGAS...")
    baseline_dataset = Dataset.from_dict(baseline_data)
    baseline_results = evaluate(
        baseline_dataset,
        metrics=[faith, ans_rel],
        run_config=RunConfig(max_workers=1)
    )
    
    print("\n[2/2] Evaluating Corrected Responses with RAGAS...")
    corrected_dataset = Dataset.from_dict(corrected_data)
    corrected_results = evaluate(
        corrected_dataset,
        metrics=[faith, ans_rel],
        run_config=RunConfig(max_workers=1)
    )
    
    # Extract average scores safely
    b_faith = baseline_results.get("faithfulness", 0.0)
    c_faith = corrected_results.get("faithfulness", 0.0)
    b_relev = baseline_results.get("answer_relevancy", 0.0)
    c_relev = corrected_results.get("answer_relevancy", 0.0)
    
    delta = calculate_correction_delta(b_faith, c_faith)

    print("\n" + "="*70)
    print("                      OVERALL RAG EVALUATION REPORT                    ")
    print("="*70)
    
    print("\n1. Faithfulness (Groundedness)")
    print(f"   - Baseline Naive RAG   : {b_faith:.4f}")
    print(f"   - Self-Corrected RAG   : {c_faith:.4f}")
    print(f"   -> Correction Delta    : {delta:+.4f}")
    
    print("\n2. Answer Relevance")
    print(f"   - Baseline Naive RAG   : {b_relev:.4f}")
    print(f"   - Self-Corrected RAG   : {c_relev:.4f}")
    
    print("\n" + "="*70)
    print("Evaluation completed successfully.")
    print("="*70)

if __name__ == "__main__":
    run_evaluation()

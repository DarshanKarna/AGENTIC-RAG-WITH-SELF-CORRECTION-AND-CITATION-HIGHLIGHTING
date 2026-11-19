import os
import sys
import json
import traceback
import argparse
import subprocess

MODELS = ["gemma2-legal", "qwen-legal", "gemma4:e2b", "qwen3:latest"]

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None)
    return parser.parse_args()

def run_worker(model_name):
    # This runs the actual evaluation for one model
    os.environ["RAG_LLM_MODEL"] = model_name
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    
    import transformers.utils.import_utils
    transformers.utils.import_utils.check_torch_load_is_safe = lambda: None

    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import Faithfulness, AnswerRelevancy
    from ragas.run_config import RunConfig
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper

    from langchain_ollama import ChatOllama
    from langchain_huggingface import HuggingFaceEmbeddings
    from self_correcting_rag import app

    TEST_QUERIES = [
        "संविधानको धारा ५ मा के व्यवस्था छ?",
        "नेपालमा राष्ट्रपतिको निर्वाचन कसरी हुन्छ?",
        "मुलुकी अपराध संहिता अनुसार चोरीको सजाय के हो?",
        "नेपालको संविधान अनुसार मौलिक हकहरु के के हुन्?",
        "सर्वोच्च अदालतको अधिकारक्षेत्र के हो?"
    ]
    
    print(f"\n{'='*70}")
    print(f"Evaluating Model: {model_name}")
    print(f"{'='*70}\n")
    
    eval_llm = ChatOllama(model=model_name, temperature=0, base_url="http://localhost:11434", num_ctx=8192)
    eval_embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3", model_kwargs={'device': 'cuda'})
    
    eval_llm_wrapped = LangchainLLMWrapper(eval_llm)
    eval_embeddings_wrapped = LangchainEmbeddingsWrapper(eval_embeddings)
    
    faith = Faithfulness(llm=eval_llm_wrapped)
    ans_rel = AnswerRelevancy(llm=eval_llm_wrapped, embeddings=eval_embeddings_wrapped)
    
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
        
        try:
            final_output = app.invoke(initial_state)
            
            contexts = [doc.page_content for doc in final_output.get("documents", [])]
            if not contexts:
                contexts = [""]
                
            baseline_ans = final_output.get("baseline_draft", final_output.get("draft_answer", ""))
            corrected_ans = final_output.get("draft_answer", "")
            
            baseline_data["question"].append(query)
            baseline_data["answer"].append(baseline_ans)
            baseline_data["contexts"].append(contexts)
            
            corrected_data["question"].append(query)
            corrected_data["answer"].append(corrected_ans)
            corrected_data["contexts"].append(contexts)
        except Exception as e:
            print(f"Error evaluating query '{query}': {e}")
            traceback.print_exc()
            
    print(f"\n[1/2] Evaluating Baseline Responses for {model_name}...")
    baseline_dataset = Dataset.from_dict(baseline_data)
    baseline_results = evaluate(
        baseline_dataset,
        metrics=[faith, ans_rel],
        run_config=RunConfig(max_workers=1)
    )
    
    print(f"\n[2/2] Evaluating Corrected Responses for {model_name}...")
    corrected_dataset = Dataset.from_dict(corrected_data)
    corrected_results = evaluate(
        corrected_dataset,
        metrics=[faith, ans_rel],
        run_config=RunConfig(max_workers=1)
    )
    
    b_faith = baseline_results.get("faithfulness", 0.0)
    c_faith = corrected_results.get("faithfulness", 0.0)
    b_relev = baseline_results.get("answer_relevancy", 0.0)
    c_relev = corrected_results.get("answer_relevancy", 0.0)
    
    metrics = {
        "baseline_faithfulness": b_faith,
        "corrected_faithfulness": c_faith,
        "baseline_answer_relevance": b_relev,
        "corrected_answer_relevance": c_relev
    }
    
    out_file = os.path.join(os.path.dirname(__file__), f"{model_name.replace(':', '_')}_eval.json")
    with open(out_file, 'w') as f:
        json.dump(metrics, f, indent=4)
        
    print(f"Saved metrics for {model_name} to {out_file}")

if __name__ == "__main__":
    args = get_args()
    if args.model:
        run_worker(args.model)
    else:
        # Run all models via subprocess
        for model in MODELS:
            print(f"Launching evaluation for {model}...")
            subprocess.run([sys.executable, __file__, "--model", model], check=True)
        print("All evaluations complete.")

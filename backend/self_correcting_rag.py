"""
self_correcting_rag.py — Self-Correcting Agentic RAG
Lives in backend/. Run via: python backend/api.py (from project root)
CHROMA_DB_DIR resolves relative to project root via __file__.
"""

import os, sys, json, re, warnings, threading
from typing import TypedDict, List, Dict, Any, Tuple

import transformers.utils.import_utils
transformers.utils.import_utils.check_torch_load_is_safe = lambda: None

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import nltk
import torch as _torch

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END

try:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
except Exception:
    pass

# ── Paths ─────────────────────────────────────────────────────────────────
# backend/ lives one level inside the project root; data/ is at root level.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_DB_DIR  = os.path.join(_ROOT, "data", "chroma_db")
COLLECTION_NAME = "document_chunks"
EMBEDDING_MODEL = "BAAI/bge-m3"
LLM_MODEL       = os.environ.get("RAG_LLM_MODEL", "qwen3:latest")
NLI_MODEL_NAME  = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"

# ── Logging ───────────────────────────────────────────────────────────────
class Colors:
    HEADER='\033[95m'; BLUE='\033[94m'; CYAN='\033[96m'; GREEN='\033[92m'
    YELLOW='\033[93m'; RED='\033[91m'; ENDC='\033[0m'; BOLD='\033[1m'

def log_agent(name, msg, color=Colors.CYAN):
    print(f"\n{color}{Colors.BOLD}[{name.upper()}]{Colors.ENDC}{color} {msg}{Colors.ENDC}")

# ── Model init ────────────────────────────────────────────────────────────
print(f"{Colors.BOLD}{Colors.HEADER}=== INITIALIZING SYSTEM MODELS ==={Colors.ENDC}")

_gpu = _torch.cuda.is_available()
_device = "cuda" if _gpu else "cpu"
if not _gpu:
    print("\n[WARNING] CUDA GPU not detected by PyTorch! Falling back to CPU. Performance will be severely degraded.")
    print("Please ensure PyTorch with CUDA support is installed.\n")
print(f"[0/3] Device: {_device.upper()} {'(' + _torch.cuda.get_device_name(0) + ')' if _gpu else '(CPU fallback)'}")

print("[1/3] Initializing Embeddings & ChromaDB...")
embedding_fn = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={'device': _device},
    encode_kwargs={'normalize_embeddings': True, 'batch_size': 64},
)
vectorstore = Chroma(
    persist_directory=CHROMA_DB_DIR,
    collection_name=COLLECTION_NAME,
    embedding_function=embedding_fn,
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

print("[2/3] Connecting to Ollama LLM...")
llm = ChatOllama(
    model=LLM_MODEL, temperature=0,
    base_url="http://localhost:11434",
    num_ctx=8192, num_gpu=-1,
)

translate_llm = ChatOllama(
    model="qwen3:latest", temperature=0,
    base_url="http://localhost:11434",
    num_ctx=2048, num_gpu=-1,
)

print("[3/3] Loading NLI mDeBERTa Cross-Encoder...")
from sentence_transformers import CrossEncoder
nli_model = CrossEncoder(NLI_MODEL_NAME, device=_device, max_length=512)

print(f"{Colors.GREEN}{Colors.BOLD}System initialized!{Colors.ENDC}\n")

# ── GPU warm-up (background thread — fires immediately on startup) ─────────
def _warmup():
    """
    Sends a tiny dummy workload through every component so GPU kernels are
    compiled and KV-cache is allocated before the first real request arrives.
    The first real query will be fast instead of paying the cold-start penalty.
    """
    try:
        print("[WARMUP] Firing GPU warm-up in background...")
        # 1. Embed a short string (loads CUDA kernels for the encoder)
        embedding_fn.embed_query("warmup")

        # 2. NLI — one pair (loads DeBERTa CUDA kernels)
        nli_model.predict([("warmup premise", "warmup hypothesis")])

        # 3. Ollama — one-token generation (loads model weights into VRAM,
        #    fills the KV-cache allocator, triggers cuBLAS init)
        llm.invoke("Reply with just the word OK.")

        print(f"{Colors.GREEN}[WARMUP] GPU warm-up complete — first query will be fast.{Colors.ENDC}")
    except Exception as e:
        print(f"[WARMUP] Warm-up skipped ({e})")

threading.Thread(target=_warmup, daemon=True).start()

# ── Graph State ───────────────────────────────────────────────────────────
class GraphState(TypedDict):
    question: str
    original_question: str
    translated_question: str
    language: str
    documents: List[Any]
    draft_answer: str
    baseline_draft: str
    baseline_hallucinated: List[str]
    drafts: List[str]
    flagged_sentences: List[str]
    documents_relevant: str
    hallucination_retries: int
    retrieval_retries: int
    verified_citations: List[Dict[str, str]]

# ── Helpers ───────────────────────────────────────────────────────────────
def is_nepali(text: str) -> bool:
    return bool(re.search(r'[\u0900-\u097F]', text))

def parse_grader_response(text: str) -> str:
    try:
        clean = re.sub(r"^```json\s*", "", text.strip())
        clean = re.sub(r"\s*```$", "", clean)
        data  = json.loads(clean)
        if "binary_score" in data:
            return data["binary_score"].lower().strip()
    except Exception:
        pass
    m = re.search(r'"binary_score"\s*:\s*"([^"]+)"', text)
    if m:
        return m.group(1).lower().strip()
    return "yes" if "yes" in text.lower() else "no"

def compute_entailment_scores(sentence: str, documents: List[Any]) -> Tuple[float, Any]:
    if not documents:
        return 0.0, None
    pairs, pair_to_doc = [], []
    for doc in documents:
        try:
            sents = nltk.sent_tokenize(doc.page_content)
        except Exception:
            sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', doc.page_content) if s.strip()] or [doc.page_content]
        for s in sents:
            pairs.append((s.strip(), sentence))
            pair_to_doc.append(doc)
    if not pairs:
        return 0.0, None
    logits = nli_model.predict(pairs)
    logits = np.atleast_2d(logits)
    e_x    = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs  = e_x / e_x.sum(axis=-1, keepdims=True)
    idx    = int(np.argmax(probs[:, 0]))
    return float(probs[idx, 0]), pair_to_doc[idx]

# ── LangGraph Nodes ───────────────────────────────────────────────────────
def language_translation_node(state):
    orig = state["original_question"]
    is_ne = is_nepali(orig)
    lang = "ne" if is_ne else "en"
    target_lang = "English" if is_ne else "Nepali"
    
    log_agent("TRANSLATOR", f"Detected {lang.upper()}, translating to {target_lang}...", Colors.BLUE)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", f"You are a strict bilingual translator. Your ONLY task is to translate the text exactly into {target_lang}.\n"
                   f"RULES:\n"
                   f"1. STRICTLY DO NOT ANSWER the question.\n"
                   f"2. DO NOT provide explanations.\n"
                   f"3. Output ONLY the translation.\n\n"
                   f"Example 1:\n"
                   f"Text: 'What is the penalty for murder?'\n"
                   f"Translation: 'हत्याको सजाय के हो?'\n\n"
                   f"Example 2:\n"
                   f"Text: 'संविधानको धारा ५ मा के छ?'\n"
                   f"Translation: 'What is in Article 5 of the constitution?'"),
        ("human", "Text: '{text}'\nTranslation:")
    ])
    
    resp = (prompt | translate_llm).invoke({"text": orig})
    translated = resp.content.strip().strip('"')
    
    log_agent("TRANSLATOR", f"Translated query: '{translated}'", Colors.BLUE)
    
    return {
        "language": lang,
        "translated_question": translated,
    }

def retrieval_node(state):
    orig = state["question"]
    trans = state.get("translated_question", "")
    
    log_agent("RETRIEVER", f"Retrieving for original query...", Colors.BLUE)
    docs1 = retriever.invoke(orig)
    
    docs2 = []
    if trans:
        log_agent("RETRIEVER", f"Retrieving for translated query...", Colors.BLUE)
        docs2 = retriever.invoke(trans)
        
    # Merge and deduplicate
    seen = set()
    combined_docs = []
    for d in docs1 + docs2:
        meta = d.metadata
        uid = f"{meta.get('document_id', '')}_p{meta.get('page_number', '')}_c{meta.get('chunk_index', '')}"
        if uid not in seen:
            seen.add(uid)
            combined_docs.append(d)
            
    # Limit to top 6 to prevent context window overflow
    combined_docs = combined_docs[:6]
            
    log_agent("RETRIEVER", f"Retrieved {len(combined_docs)} unique chunks.", Colors.BLUE)
    return {"documents": combined_docs}

def document_grader_node(state):
    log_agent("GRADER", "Grading relevance...", Colors.CYAN)
    if not state["documents"]:
        return {"documents_relevant": "no"}
    context = "\n\n".join(f"--- Chunk {i+1} ---\n{d.page_content}" for i,d in enumerate(state["documents"]))
    prompt  = ChatPromptTemplate.from_messages([
        ("system", 'Grade relevance. Output ONLY: {{"binary_score":"yes"}} or {{"binary_score":"no"}}'),
        ("human",  "Question: {question}\n\nDocuments:\n{context}"),
    ])
    resp  = (prompt | llm).invoke({"question": state["question"], "context": context})
    score = parse_grader_response(resp.content)
    log_agent("GRADER", f"Score: {score.upper()}", Colors.GREEN if score=="yes" else Colors.RED)
    return {"documents_relevant": score}

def query_reformulator_node(state):
    log_agent("REFORMULATOR", "Reformulating query...", Colors.YELLOW)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Rewrite the question as a concise search query. STRICTLY DO NOT ANSWER the question. Output ONLY the query."),
        ("human",  "Question: {question}"),
    ])
    resp      = (prompt | llm).invoke({"question": state["original_question"]})
    new_query = resp.content.strip().strip('"')
    
    target_lang = "English" if state.get("language") == "ne" else "Nepali"
    prompt2 = ChatPromptTemplate.from_messages([
        ("system", f"You are a strict bilingual translator. Your ONLY task is to translate the text exactly into {target_lang}.\n"
                   f"RULES:\n"
                   f"1. STRICTLY DO NOT ANSWER the question.\n"
                   f"2. DO NOT provide explanations.\n"
                   f"3. Output ONLY the translation.\n\n"
                   f"Example 1:\n"
                   f"Text: 'What is the penalty for murder?'\n"
                   f"Translation: 'हत्याको सजाय के हो?'\n\n"
                   f"Example 2:\n"
                   f"Text: 'संविधानको धारा ५ मा के छ?'\n"
                   f"Translation: 'What is in Article 5 of the constitution?'"),
        ("human", "Text: '{text}'\nTranslation:")
    ])
    resp2 = (prompt2 | translate_llm).invoke({"text": new_query})
    new_trans = resp2.content.strip().strip('"')

    log_agent("REFORMULATOR", f"New query: '{new_query}' | Trans: '{new_trans}'", Colors.YELLOW)
    return {"question": new_query, "translated_question": new_trans, "retrieval_retries": state["retrieval_retries"] + 1}

def generation_node(state):
    docs     = state["documents"]
    flagged  = state["flagged_sentences"]
    retries  = state["hallucination_retries"]

    if not docs or state["documents_relevant"] == "no":
        fallback = "I couldn't find relevant information in the knowledge base."
        return {"draft_answer": fallback}

    context = "\n\n".join(d.page_content for d in docs)

    target_lang = "Nepali" if state.get("language", "ne") == "ne" else "English"

    if flagged:
        log_agent("GENERATOR", f"Rewriting — retry {retries}/1", Colors.YELLOW)
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             f"You are a bilingual legal assistant. Rewrite the answer fixing/removing the flagged hallucinations.\n"
             f"Every sentence must be grounded in the context. Write your answer strictly in {target_lang}.\n"
             "Context:\n{context}\nPrevious draft:\n{draft_answer}\nFlagged:\n{flagged}\n"
             "Constraints: short standalone sentences, no bullet points."),
            ("human", "Question: {question}"),
        ])
        resp = (prompt | llm).invoke({
            "context": context, "draft_answer": state["draft_answer"],
            "flagged": "\n".join(f"- {s}" for s in flagged),
            "question": state["original_question"],
        })
    else:
        log_agent("GENERATOR", "Generating first draft...", Colors.GREEN)
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             f"You are a bilingual legal assistant. Answer strictly from context. Write your answer strictly in {target_lang}.\n"
             "Constraints: short standalone sentences, no bullet points."),
            ("human", "Context:\n{context}\n\nQuestion: {question}"),
        ])
        resp = (prompt | llm).invoke({"context": context, "question": state["original_question"]})

    answer = resp.content.strip()
    log_agent("GENERATOR", f'Draft: "{answer[:120]}..."', Colors.GREEN)
    drafts = list(state.get("drafts") or []) + [answer]
    result = {"draft_answer": answer, "drafts": drafts}
    if not state.get("baseline_draft"):
        result["baseline_draft"] = answer
    return result

def nli_critic_node(state):
    answer = state["draft_answer"]
    docs   = state["documents"]
    log_agent("NLI CRITIC", "Running sentence-level NLI...", Colors.CYAN)

    if "couldn't find relevant" in answer.lower():
        return {"flagged_sentences": [], "verified_citations": []}

    # Custom sentence tokenization to handle Nepali Purna Viram ('।')
    segments = [s.strip() for s in re.split(r'(?<=[।॥])\s*', answer) if s.strip()]
    sentences = []
    for seg in segments:
        sentences.extend(nltk.tokenize.sent_tokenize(seg))

    flagged, citations = [], []

    for i, sent in enumerate(sentences, 1):
        score, winning_doc = compute_entailment_scores(sent, docs)
        if score >= 0.80:
            log_agent("NLI CRITIC", f"S{i} PASS ({score:.4f})", Colors.GREEN)
            meta     = getattr(winning_doc, "metadata", {})
            doc_id   = meta.get("document_id", "doc_unknown")
            page_num = meta.get("page_number", "0")
            chunk_ix = meta.get("chunk_index", "0")
            citations.append({
                "sentence":    sent,
                "chunk_id":    f"{doc_id}_p{page_num}_c{chunk_ix}",
                "nli_score":   round(score, 4),
                "source_text": getattr(winning_doc, "page_content", ""),
                "document_id": doc_id,
                "page_number": page_num,
            })
        else:
            log_agent("NLI CRITIC", f"S{i} FAIL ({score:.4f}) — flagged", Colors.RED)
            flagged.append(sent)

    retries = state["hallucination_retries"]
    result  = {
        "flagged_sentences":  flagged,
        "verified_citations": citations,
        "hallucination_retries": retries + 1 if flagged else retries,
    }
    if not state.get("baseline_hallucinated"):
        result["baseline_hallucinated"] = list(flagged)
    return result

# ── Routing ───────────────────────────────────────────────────────────────
def decide_after_grading(state):
    if state["documents_relevant"] == "yes":
        return "generate"
    if state["retrieval_retries"] < 1:
        return "query_reformulate"
    return "generate"

def decide_after_nli(state):
    if not state["flagged_sentences"]:
        log_agent("NLI CRITIC", "All sentences verified.", Colors.GREEN)
        return "end"
    if state["hallucination_retries"] < 2:
        log_agent("NLI CRITIC", f"Retry {state['hallucination_retries']}/1", Colors.YELLOW)
        return "generate"
    log_agent("NLI CRITIC", "Max retries reached.", Colors.RED)
    return "end"

# ── Graph build ───────────────────────────────────────────────────────────
_wf = StateGraph(GraphState)
_wf.add_node("translate",         language_translation_node)
_wf.add_node("retrieve",          retrieval_node)
_wf.add_node("grade_documents",   document_grader_node)
_wf.add_node("query_reformulate", query_reformulator_node)
_wf.add_node("generate",          generation_node)
_wf.add_node("nli_critic",        nli_critic_node)
_wf.add_edge(START, "translate")
_wf.add_edge("translate", "retrieve")
_wf.add_edge("retrieve", "grade_documents")
_wf.add_edge("query_reformulate", "retrieve")
_wf.add_edge("generate", "nli_critic")
_wf.add_conditional_edges("grade_documents", decide_after_grading,
    {"generate": "generate", "query_reformulate": "query_reformulate"})
_wf.add_conditional_edges("nli_critic", decide_after_nli,
    {"generate": "generate", "end": END})
app = _wf.compile()

# ── Public runner ─────────────────────────────────────────────────────────
def run_pipeline(question: str) -> dict:
    print(f"\n{'='*70}\n[PIPELINE] '{question}'\n{'='*70}")
    out = app.invoke({
        "question": question, "original_question": question,
        "translated_question": "", "language": "ne",
        "documents": [], "draft_answer": "", "baseline_draft": "",
        "baseline_hallucinated": [], "drafts": [], "flagged_sentences": [],
        "documents_relevant": "no", "hallucination_retries": 0,
        "retrieval_retries": 0, "verified_citations": [],
    })
    payload = {
        "baseline": {
            "answer": out.get("baseline_draft") or out["draft_answer"],
            "hallucinated_sentences": out.get("baseline_hallucinated", []),
        },
        "corrected": {
            "answer": out["draft_answer"],
            "citations": out.get("verified_citations", []),
        },
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload

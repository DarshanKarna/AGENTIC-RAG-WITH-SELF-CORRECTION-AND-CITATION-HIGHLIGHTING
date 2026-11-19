# दफा AI: Nepali Legal RAG System
### Agentic RAG with Self-Correction, Domain Fine-Tuning, and Citation Highlighting

A 4th-semester AI project at Kathmandu University, implementing a highly specialized Retrieval-Augmented Generation (RAG) pipeline for Nepali legal and regulatory question-answering.

Developed by **Darshan Karna**.

---

## Overview

Generic RAG pipelines often struggle with complex legal texts, leading to hallucinations and unsupported claims. **दफा AI** solves this by combining two major innovations:
1. **Domain-Specific Fine-Tuning:** We fine-tuned the Qwen3 model specifically on a vast corpus of Nepali and English legal documents to create `Qwen-Legal`, dramatically improving its foundational understanding of Nepali law.
2. **Self-Correcting NLI Architecture:** Every generated answer is checked for entailment against its source context using a Natural Language Inference (NLI) critic. Any unsupported sentences trigger an automatic correction loop before the final answer is presented to the user.

---

## The Legal Corpus

Our custom legal corpus consists of **8,870 high-quality examples** extracted from 1,073 source documents.

| Language Distribution | Document Types |
| :--- | :--- |
| **English**: 7,587 examples (85.5%) | Legislative Bills (5,746), Statutes (1,796), Case Law (564), Indices (279), Fiscal Policies (205), Regulatory Directives (197), Circulars (71), Annual Reports (10), Logs (2) |
| **Nepali**: 1,283 examples (14.5%) | Includes bilingual Act pairs and native Devnagari texts |

*(See the generated `fig_language_dist.pdf` and `fig_doctype_dist.pdf` in the root directory for detailed corpus visualizations).*

---

## Architecture & Model Stack

```text
User Query
    │
    ▼
Embedding (BAAI/bge-m3) → ChromaDB Vector Retrieval
    │
    ▼
Generator (`Qwen-Legal` fine-tuned model via Ollama)
    │
    ▼
NLI Critic (mDeBERTa-v3) ──(Hallucination Detected)──> Self-Correction Loop 
    │ (All sentences verified)
    ▼
Final Answer + Exact Source Citations
```

### Models Used
- **Embeddings:** `BAAI/bge-m3` (Multilingual dense retrieval, 1024-dim)
- **NLI Critic:** `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`
- **Generator:** `Qwen-Legal` (Fine-tuned Qwen3 8B using LoRA: r=16, alpha=16)
- **OCR (Scanned PDFs):** EasyOCR with Tesseract fallback

---

## Evaluation Results

We evaluated our specialized architecture against a naive baseline RAG system using a rigorous NLI entailment metric. 

- **Baseline RAG (Qwen 3 Base):** Average Faithfulness Score of **0.62**
- **Self-Correcting (Qwen-Legal):** Average Faithfulness Score of **0.68**

The fine-tuned model, combined with the NLI critic, significantly outperforms the baseline by strictly grounding its responses and effectively suppressing hallucinations in complex legal queries.

---

## Setup & Installation

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) running locally.

### 1. Backend & Environment Setup
Install dependencies and prepare your environment:
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Running the Application
We have streamlined the execution process. You do not need to run the frontend and backend separately. 

Simply execute the batch script from the root directory:
```bash
start_backend.bat
```
This will start the FastAPI backend on port `8001` and automatically serve the premium web UI. 
Open your browser and navigate to: **http://localhost:8001**

---

## Repository Structure

```text
data/                  Source PDF corpus, organized by category
frontend/              Vanilla HTML/CSS/JS web interface (served via backend)
matrix/                Evaluation logs, metric scripts, and comparison graphs
api.py                 FastAPI backend (serves both API and Frontend)
self_correcting_rag.py Agentic self-correction RAG pipeline logic
train_qwen_lora.py     LoRA fine-tuning script for Qwen-Legal
evaluate.py            RAGAS-based automated evaluation suite
generate_corpus_charts.py Script to generate publication-ready dataset figures
```

---

**Author**: Darshan Karna  
**License**: MIT

"""
api.py - FastAPI Backend Service for Self-Correcting RAG
=========================================================
"""

import sys
import uuid
import tempfile
import os
import shutil
import re
import time
import fitz  # PyMuPDF
import tiktoken
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

import self_correcting_rag as rag_module
from self_correcting_rag import run_pipeline, vectorstore, llm as default_llm
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ── Baseline RAG chain (no NLI, single-pass) ──────────────────────────────
_baseline_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

def _format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

_BASELINE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful Nepali legal assistant. "
     "Answer the question strictly based on the provided context. "
     "Do not introduce any external information or facts."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

def _run_baseline(question: str, model_name: str) -> dict:
    """Simple single-pass RAG — no grading, no NLI loop."""
    _llm = ChatOllama(
        model=model_name, temperature=0,
        base_url="http://localhost:11434",
        num_ctx=4096, num_gpu=-1,
    )
    chain = (
        {"context": _baseline_retriever | _format_docs, "question": RunnablePassthrough()}
        | _BASELINE_PROMPT | _llm | StrOutputParser()
    )
    answer = chain.invoke(question)
    return {
        "baseline": {"answer": answer, "hallucinated_sentences": []},
        "corrected": {"answer": answer, "citations": []},
    }


def process_pdf(file_path: str, filename: str) -> list[dict[str, str | dict[str, str]]]:
    doc = fitz.open(file_path)
    chunks: list[dict[str, str | dict[str, str]]] = []
    chunk_size, overlap = 500, 50
    sanitized_name = re.sub(r'[^a-zA-Z0-9]', '_', filename.lower()).strip('_') or "uploaded_pdf"
    document_id = f"pdf_{sanitized_name}_{uuid.uuid4().hex[:4]}"
    try:
        enc = tiktoken.get_encoding("cl100k_base")
    except Exception:
        enc = None
    global_chunk_idx = 0
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        page_text = page.get_text().strip()
        if not page_text:
            continue
        if enc:
            tokens = enc.encode(page_text)
            start = 0
            while start < len(tokens):
                end = min(start + chunk_size, len(tokens))
                chunk_text = enc.decode(tokens[start:end]).strip()
                if chunk_text:
                    chunks.append({"text": chunk_text, "metadata": {
                        "document_id": document_id, "page_number": str(page_num + 1),
                        "chunk_index": str(global_chunk_idx), "source": filename
                    }})
                    global_chunk_idx += 1
                start += chunk_size - overlap
        else:
            words = page_text.split()
            start = 0
            while start < len(words):
                end = min(start + chunk_size, len(words))
                chunk_text = " ".join(words[start:end]).strip()
                if chunk_text:
                    chunks.append({"text": chunk_text, "metadata": {
                        "document_id": document_id, "page_number": str(page_num + 1),
                        "chunk_index": str(global_chunk_idx), "source": filename
                    }})
                    global_chunk_idx += 1
                start += chunk_size - overlap
    return chunks


app = FastAPI(title="Self-Correcting Agentic RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str
    model: Optional[str] = None   # e.g. "qwen-legal:latest", "gemma2-legal:latest"
    mode:  Optional[str] = "agentic"  # "agentic" | "baseline"


@app.get("/api/health")
async def health():
    """Lightweight keepalive — frontend pings this to detect crashes."""
    return {"status": "ok"}


@app.post("/api/chat")
async def chat_endpoint(request_data: QueryRequest):
    question = request_data.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    requested_model = (request_data.model or rag_module.LLM_MODEL).strip()
    mode = (request_data.mode or "agentic").strip().lower()

    # ── Baseline mode: simple single-pass, no NLI ──
    if mode == "baseline":
        try:
            t0 = time.time()
            result = _run_baseline(question, requested_model)
            result["inference_time_ms"] = round((time.time() - t0) * 1000)
            result["model_used"] = requested_model
            result["mode"] = "baseline"
            return result
        except Exception as e:
            print(f"ERROR in Baseline RAG: {repr(e)}")
            raise HTTPException(status_code=500, detail=f"Baseline RAG error: {str(e)}")

    # ── Agentic mode: full self-correcting pipeline ──
    if requested_model != rag_module.LLM_MODEL:
        rag_module.llm = ChatOllama(
            model=requested_model, temperature=0,
            base_url="http://localhost:11434",
            num_ctx=4096, num_gpu=-1,
        )
    else:
        rag_module.llm = default_llm

    try:
        t0 = time.time()
        result = run_pipeline(question)
        result["inference_time_ms"] = round((time.time() - t0) * 1000)
        result["model_used"] = requested_model
        result["mode"] = "agentic"
        return result
    except Exception as e:
        print(f"ERROR in Agentic RAG Pipeline: {repr(e)}")
        raise HTTPException(status_code=500, detail=f"RAG pipeline error: {str(e)}")


@app.post("/api/upload")
async def upload_pdf_endpoint(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    temp_dir = tempfile.mkdtemp()
    temp_file_path = os.path.join(temp_dir, file.filename)
    try:
        with open(temp_file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        chunks = process_pdf(temp_file_path, file.filename)
        if not chunks:
            raise HTTPException(status_code=400, detail="No readable text extracted from PDF.")
        texts     = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        ids       = [f"{c['metadata']['document_id']}_p{c['metadata']['page_number']}_c{c['metadata']['chunk_index']}" for c in chunks]
        vectorstore.add_texts(texts=texts, metadatas=metadatas, ids=ids)
        return {"status": "success", "filename": file.filename, "chunks_count": len(chunks)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF ingestion failed: {str(e)}")
    finally:
        try:
            shutil.rmtree(temp_dir)
        except Exception:
            pass


@app.get("/api/models")
async def list_models():
    import subprocess, json as _json
    try:
        out  = subprocess.check_output(["ollama", "list", "--json"], timeout=5, stderr=subprocess.DEVNULL)
        data = _json.loads(out)
        names = [m["name"] for m in data.get("models", [])]
    except Exception:
        try:
            out = subprocess.check_output(["ollama", "list"], timeout=5, stderr=subprocess.DEVNULL).decode("utf-8", errors="replace")
            names = [line.split()[0].strip() for line in out.strip().splitlines()[1:] if line.strip()]
        except Exception:
            names = []
    return {"models": names}


if __name__ == "__main__":
    print("\nStarting Uvicorn server on http://0.0.0.0:8001 ...")
    uvicorn.run("api:app", host="0.0.0.0", port=8001, reload=False)


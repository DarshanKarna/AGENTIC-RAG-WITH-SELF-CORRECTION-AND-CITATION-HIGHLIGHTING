"""
api.py — FastAPI entry-point
Run from project root: python backend/api.py
"""

import sys, os
# Ensure imports resolve correctly when run as `python backend/api.py`
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import uuid, tempfile, shutil, re, time
import fitz          # PyMuPDF
import tiktoken
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional
import uvicorn

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

# ── Backend modules (same dir) ────────────────────────────────────────────
import self_correcting_rag as rag_module
from self_correcting_rag import run_pipeline, vectorstore, llm as default_llm
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ── Baseline single-pass RAG ──────────────────────────────────────────────
_bl_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

_BL_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful Nepali legal assistant. "
     "Answer strictly from the provided context. No external facts."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

def _fmt(docs):
    return "\n\n".join(d.page_content for d in docs)

def _run_baseline(question: str, model_name: str) -> dict:
    _llm = ChatOllama(
        model=model_name, temperature=0,
        base_url="http://localhost:11434",
        num_ctx=8192, num_gpu=-1,
    )
    chain  = ({"context": _bl_retriever | _fmt, "question": RunnablePassthrough()}
              | _BL_PROMPT | _llm | StrOutputParser())
    answer = chain.invoke(question)
    return {
        "baseline": {"answer": answer, "hallucinated_sentences": []},
        "corrected": {"answer": answer, "citations": []},
    }

# ── PDF chunker ───────────────────────────────────────────────────────────
def process_pdf(path: str, filename: str) -> list:
    doc   = fitz.open(path)
    chunks, chunk_size, overlap = [], 500, 50
    sname = re.sub(r'[^a-zA-Z0-9]', '_', filename.lower()).strip('_') or "pdf"
    docid = f"pdf_{sname}_{uuid.uuid4().hex[:4]}"
    try:
        enc = tiktoken.get_encoding("cl100k_base")
    except Exception:
        enc = None
    idx = 0
    for pg in range(len(doc)):
        text = doc.load_page(pg).get_text().strip()
        if not text:
            continue
        if enc:
            toks  = enc.encode(text)
            start = 0
            while start < len(toks):
                end   = min(start + chunk_size, len(toks))
                chunk = enc.decode(toks[start:end]).strip()
                if chunk:
                    chunks.append({"text": chunk, "metadata": {
                        "document_id": docid, "page_number": str(pg+1),
                        "chunk_index": str(idx), "source": filename}})
                    idx += 1
                start += chunk_size - overlap
        else:
            words = text.split(); start = 0
            while start < len(words):
                end   = min(start + chunk_size, len(words))
                chunk = " ".join(words[start:end]).strip()
                if chunk:
                    chunks.append({"text": chunk, "metadata": {
                        "document_id": docid, "page_number": str(pg+1),
                        "chunk_index": str(idx), "source": filename}})
                    idx += 1
                start += chunk_size - overlap
    return chunks

# ── FastAPI app ───────────────────────────────────────────────────────────
app = FastAPI(title="Nepali Legal RAG API", version="2.0.0")
app.add_middleware(CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"])

# ── Serve frontend static files ───────────────────────────────────────────
_FRONTEND = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")

@app.get("/")
async def serve_index():
    return FileResponse(os.path.join(_FRONTEND, "index.html"))

# Mount static assets (style.css, app.js, etc.) — must come after /api routes


class QueryRequest(BaseModel):
    question: str
    model:    Optional[str] = None    # ollama model name
    mode:     Optional[str] = "agentic"  # "agentic" | "baseline"

@app.get("/api/health")
async def health():
    return {"status": "ok"}

@app.post("/api/chat")
def chat(req: QueryRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(400, "Question cannot be empty.")

    model = (req.model or rag_module.LLM_MODEL).strip()
    mode  = (req.mode  or "agentic").strip().lower()

    # ── Baseline path ────────────────────────────────────────────────────
    if mode == "baseline":
        try:
            t0     = time.time()
            result = _run_baseline(question, model)
            result.update(inference_time_ms=round((time.time()-t0)*1000),
                          model_used=model, mode="baseline")
            return result
        except Exception as e:
            print(f"[BASELINE ERROR] {e!r}")
            raise HTTPException(500, f"Baseline error: {e}")

    # ── Agentic path ─────────────────────────────────────────────────────
    if model != rag_module.LLM_MODEL:
        rag_module.llm = ChatOllama(
            model=model, temperature=0,
            base_url="http://localhost:11434",
            num_ctx=8192, num_gpu=-1,
        )
    else:
        rag_module.llm = default_llm

    try:
        t0     = time.time()
        result = run_pipeline(question)
        result.update(inference_time_ms=round((time.time()-t0)*1000),
                      model_used=model, mode="agentic")
        return result
    except Exception as e:
        print(f"[AGENTIC ERROR] {e!r}")
        raise HTTPException(500, f"Pipeline error: {e}")

@app.post("/api/upload")
def upload(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files supported.")
    tmp = tempfile.mkdtemp()
    try:
        path = os.path.join(tmp, file.filename)
        with open(path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        chunks = process_pdf(path, file.filename)
        if not chunks:
            raise HTTPException(400, "No text extracted from PDF.")
        vectorstore.add_texts(
            texts    =[c["text"]     for c in chunks],
            metadatas=[c["metadata"] for c in chunks],
            ids=["{document_id}_p{page_number}_c{chunk_index}".format(**c["metadata"]) for c in chunks],
        )
        return {"status": "success", "filename": file.filename, "chunks_count": len(chunks)}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Upload failed: {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

@app.get("/api/models")
async def list_models():
    import subprocess, json as _j
    try:
        out   = subprocess.check_output(["ollama","list","--json"], timeout=5, stderr=subprocess.DEVNULL)
        names = [m["name"] for m in _j.loads(out).get("models", [])]
    except Exception:
        try:
            out   = subprocess.check_output(["ollama","list"], timeout=5, stderr=subprocess.DEVNULL).decode("utf-8","replace")
            names = [l.split()[0].strip() for l in out.splitlines()[1:] if l.strip()]
        except Exception:
            names = []
    return {"models": names}

if __name__ == "__main__":
    # Mount frontend static files (after all /api routes are registered)
    if os.path.isdir(_FRONTEND):
        app.mount("/", StaticFiles(directory=_FRONTEND, html=True), name="static")
    print("\nStarting on http://0.0.0.0:8001 …")
    print(f"Open: http://localhost:8001\n")
    uvicorn.run("api:app", host="0.0.0.0", port=8001, reload=False)

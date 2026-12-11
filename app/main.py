import json
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from . import store
from .config import CORS_ORIGINS, MAX_UPLOAD_MB
from .ingest import pdf_to_chunks
from .llm import stream_answer

app = FastAPI(title="Chat with Your Documents")
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])


class ChatRequest(BaseModel):
    question: str
    doc_ids: list[str] | None = None
    history: list[dict] = []


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/documents")
def documents():
    return store.list_documents()


@app.post("/api/documents")
async def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
    try:
        chunks, pages = pdf_to_chunks(data)
    except Exception:
        raise HTTPException(400, "Could not read this PDF.")
    if not chunks:
        raise HTTPException(422, "No text found. Scanned PDFs need OCR first.")
    doc_id = uuid.uuid4().hex[:12]
    store.add_document(doc_id, file.filename, chunks)
    return {"id": doc_id, "filename": file.filename, "pages": pages, "chunks": len(chunks)}


@app.delete("/api/documents/{doc_id}")
def remove(doc_id: str):
    store.delete_document(doc_id)
    return {"ok": True}


def sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@app.post("/api/chat")
def chat(req: ChatRequest):
    def events():
        try:
            passages = store.retrieve(req.question, req.doc_ids)
            yield sse({"type": "sources", "sources": [{**p, "index": i + 1} for i, p in enumerate(passages)]})
            if not passages:
                yield sse({"type": "token", "text": "Upload a PDF first, then ask your question."})
            else:
                for piece in stream_answer(req.question, passages, req.history):
                    yield sse({"type": "token", "text": piece})
            yield sse({"type": "done"})
        except Exception as e:  # surface API errors to the UI instead of a dropped stream
            yield sse({"type": "error", "message": str(e)})

    return StreamingResponse(events(), media_type="text/event-stream")

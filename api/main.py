from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Optional
import io
import sys
import os
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import pipeline
from src.table_ingest import citation_label

app = FastAPI(
    title="RAG PDF Chatbot API",
    description="RAG pipeline with hybrid search, optional reranking, and citation verification.",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_sessions = pipeline.sessions


class AskRequest(BaseModel):
    question: str
    session_id: Optional[str] = None
    mode: str = "personal"


class SourceDocument(BaseModel):
    source: str
    page: int
    content: str
    table_index: Optional[int] = None
    row_start: Optional[int] = None
    row_end: Optional[int] = None
    citation: Optional[str] = None


class AskResponse(BaseModel):
    answer: str
    confidence: float
    is_fallback: bool
    verified_sources: List[SourceDocument]
    unverified_sources: List[SourceDocument]
    session_id: str
    unsupported_claims: List[str] = []
    unchecked_claims: int = 0
    citation_status: str = "skipped"
    model_calls: int = 0
    timings_ms: Dict[str, float] = {}


class IngestResponse(BaseModel):
    message: str
    chunks: int
    session_id: str


class DocumentInfo(BaseModel):
    name: str
    chunks: int
    session_id: str


def _doc_to_source(doc) -> SourceDocument:
    return SourceDocument(
        source=os.path.basename(doc.metadata.get("source", "unknown")),
        page=doc.metadata.get("page", 0),
        content=doc.page_content[:300],
        table_index=doc.metadata.get("table_index"),
        row_start=doc.metadata.get("row_start"),
        row_end=doc.metadata.get("row_end"),
        citation=citation_label(doc.metadata),
    )


@app.get("/")
def root():
    return {
        "name": "RAG PDF Chatbot API",
        "version": "2.0.0",
        "docs": "/docs",
        "endpoints": ["/v1/ask", "/v1/ingest", "/v1/documents", "/v1/sessions/{session_id}", "/v1/health"]
    }


@app.get("/v1/health")
async def health():
    # async so the check answers even when every worker thread is busy.
    return {"status": "ok"}


@app.post("/v1/ingest", response_model=IngestResponse)
def ingest(file: UploadFile = File(...)):
    """
    Upload and index a PDF document.
    Returns a session_id to use in subsequent /v1/ask calls.
    """
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    try:
        upload = io.BytesIO(file.file.read())
        upload.name = os.path.basename(file.filename)
        index = pipeline.index_upload(upload, file.filename)
        session = _sessions.create(index, "personal")
    except pipeline.SessionsFull as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

    return IngestResponse(
        message=f"Successfully indexed {file.filename}",
        chunks=len(index.chunks),
        session_id=session.id
    )


@app.post("/v1/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    """
    Ask a question about an indexed document or the knowledge base.

    For personal document mode: provide session_id from /v1/ingest
    For knowledge base mode: set mode="kb". Leave session_id out to start a
    new conversation, then reuse the session_id from the response.
    """
    began = time.monotonic()
    session_id = request.session_id
    session = _sessions.get(session_id)
    created = False

    if request.mode == "kb":
        missing = "Knowledge base session not found. Omit session_id to start a new one."
        if session_id and session_id != "default":
            if session is None or session.mode != "kb":
                raise HTTPException(status_code=404, detail=missing)
        else:
            index = pipeline.knowledge_base()
            if index is None:
                raise HTTPException(
                    status_code=404,
                    detail="Knowledge base not found. Run scripts/seed_knowledge_base.py first."
                )
            try:
                session = _sessions.create(index, "kb")
            except pipeline.SessionsFull as e:
                raise HTTPException(status_code=503, detail=str(e))
            created = True

    else:
        missing = "Session not found. Upload a document via /v1/ingest first."
        if session is None or session.mode == "kb":
            raise HTTPException(status_code=404, detail=missing)

    try:
        result = pipeline.answer(session, request.question, setup_ms=(time.monotonic() - began) * 1000)
    except Exception as e:
        if created:
            # The caller never learns this id.
            _sessions.delete(session.id)
        if isinstance(e, pipeline.SessionClosed):
            raise HTTPException(status_code=404, detail=missing)
        if isinstance(e, pipeline.SessionBusy):
            raise HTTPException(status_code=409, detail=str(e))
        if isinstance(e, pipeline.PipelineTimeout):
            raise HTTPException(status_code=504, detail=str(e))
        raise

    return AskResponse(
        answer=result["answer"],
        confidence=result["confidence"],
        is_fallback=result["is_fallback"],
        verified_sources=[_doc_to_source(d) for d in result["verified_sources"]],
        unverified_sources=[_doc_to_source(d) for d in result["unverified_sources"]],
        session_id=session.id,
        unsupported_claims=result["unsupported_claims"],
        unchecked_claims=result["unchecked_claims"],
        citation_status=result["citation_status"],
        model_calls=result["model_calls"],
        timings_ms=result["timings_ms"],
    )


@app.get("/v1/documents", response_model=List[DocumentInfo])
def list_documents(session_id: Optional[str] = None):
    """
    Describe the document indexed for the given session.
    Other sessions are never listed.
    """
    session = _sessions.get(session_id)
    if session is None or session.mode == "kb":
        return []
    return [DocumentInfo(name=session.index.name, chunks=len(session.index.chunks), session_id=session_id)]


@app.delete("/v1/sessions/{session_id}", status_code=204)
def delete_session(session_id: str):
    """End a session and free its history and uploaded index."""
    if not _sessions.delete(session_id):
        raise HTTPException(status_code=404, detail="Session not found.")

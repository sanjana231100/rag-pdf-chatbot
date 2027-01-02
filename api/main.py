from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import sys
import os
import tempfile

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ingest import load_and_split_pdf
from src.table_ingest import citation_label
from src.vectorstore import build_vectorstore, drop_vectorstore, load_knowledge_base
from src.rag_chain import build_rag_chain, ask, new_session_id
from src.confidence import score_retrieval_confidence, should_fallback, build_fallback_response
from src.citation_verifier import verify_sources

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

_sessions = {}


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
        "endpoints": ["/v1/ask", "/v1/ingest", "/v1/documents", "/v1/health"]
    }


@app.get("/v1/health")
def health():
    return {"status": "ok"}


@app.post("/v1/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)):
    """
    Upload and index a PDF document.
    Returns a session_id to use in subsequent /v1/ask calls.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    vectorstore = None
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        chunks = load_and_split_pdf(tmp_path)
        for chunk in chunks:
            chunk.metadata["source"] = os.path.basename(file.filename)

        vectorstore = build_vectorstore(chunks)
        chain = build_rag_chain(vectorstore, chunks)

        session_id = new_session_id()
        _sessions[session_id] = {
            "vectorstore": vectorstore,
            "chunks": chunks,
            "chain": chain,
            "filename": file.filename,
            "mode": "personal"
        }

        return IngestResponse(
            message=f"Successfully indexed {file.filename}",
            chunks=len(chunks),
            session_id=session_id
        )

    except ValueError as e:
        drop_vectorstore(vectorstore)
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        drop_vectorstore(vectorstore)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.post("/v1/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    """
    Ask a question about an indexed document or the knowledge base.

    For personal document mode: provide session_id from /v1/ingest
    For knowledge base mode: set mode="kb". Leave session_id out to start a
    new conversation, then reuse the session_id from the response.
    """
    session_id = request.session_id
    session = _sessions.get(session_id) if session_id else None

    if request.mode == "kb":
        if session_id and session_id != "default":
            if session is None or session.get("mode") != "kb":
                raise HTTPException(
                    status_code=404,
                    detail="Knowledge base session not found. Omit session_id to start a new one."
                )
        else:
            vectorstore = load_knowledge_base()
            if vectorstore is None:
                raise HTTPException(
                    status_code=404,
                    detail="Knowledge base not found. Run scripts/seed_knowledge_base.py first."
                )
            kb_data = vectorstore.get()
            from langchain_core.documents import Document
            chunks = [
                Document(page_content=pc, metadata=meta)
                for pc, meta in zip(kb_data["documents"], kb_data["metadatas"])
            ]
            session_id = new_session_id()
            session = {
                "vectorstore": vectorstore,
                "chunks": chunks,
                "chain": build_rag_chain(vectorstore, chunks),
                "mode": "kb"
            }
            _sessions[session_id] = session

    elif session is None or session.get("mode") == "kb":
        raise HTTPException(
            status_code=404,
            detail="Session not found. Upload a document via /v1/ingest first."
        )

    vectorstore = session["vectorstore"]
    chain = session["chain"]

    confidence = score_retrieval_confidence(vectorstore, request.question)

    if should_fallback(confidence):
        fallback = build_fallback_response(request.question, confidence)
        return AskResponse(
            answer=fallback["answer"],
            confidence=confidence,
            is_fallback=True,
            verified_sources=[],
            unverified_sources=[],
            session_id=session_id
        )

    result = ask(chain, request.question, session_id=session_id)
    verification = verify_sources(result["answer"], result["source_documents"])

    return AskResponse(
        answer=result["answer"],
        confidence=confidence,
        is_fallback=False,
        verified_sources=[_doc_to_source(d) for d in verification["verified_sources"]],
        unverified_sources=[_doc_to_source(d) for d in verification["unverified_sources"]],
        session_id=session_id
    )


@app.get("/v1/documents", response_model=List[DocumentInfo])
def list_documents(session_id: Optional[str] = None):
    """
    Describe the document indexed for the given session.
    Other sessions are never listed.
    """
    session = _sessions.get(session_id) if session_id else None
    if session is None or session.get("mode") == "kb":
        return []
    return [DocumentInfo(
        name=session.get("filename", "unknown"),
        chunks=len(session.get("chunks", [])),
        session_id=session_id
    )]

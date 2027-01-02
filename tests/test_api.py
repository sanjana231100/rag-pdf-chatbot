import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from api.main import _doc_to_source, _sessions, app
from src import citation_verifier, confidence, ingest, pipeline, vectorstore


@pytest.fixture
def client():
    _sessions.clear()
    with TestClient(app) as test_client:
        yield test_client
    _sessions.clear()


def test_root_and_health(client):
    root = client.get("/")
    health = client.get("/v1/health")

    assert root.status_code == 200
    assert "/v1/ask" in root.json()["endpoints"]
    assert health.json() == {"status": "ok"}


def test_ask_unknown_session_is_404(client):
    response = client.post("/v1/ask", json={"question": "leave policy?", "session_id": "missing"})
    assert response.status_code == 404


class _Model:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def invoke(self, _messages, **_kw):
        self.calls += 1
        return AIMessage(content=self.reply)


class _Retriever:
    def __init__(self, docs):
        self.docs = docs

    def invoke(self, _query):
        return self.docs


def _session(docs=()):
    index = pipeline.Index(object(), list(docs), _Retriever(list(docs)), "policy.pdf")
    return _sessions.create(index, "personal").id


def test_ask_below_threshold_does_not_call_the_llm(client, monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("LLM should not run on fallback")

    monkeypatch.setattr(pipeline, "shared_chat_model", boom)
    monkeypatch.setattr(confidence, "score_retrieval_confidence", lambda _vs, _q: 0.12)

    response = client.post("/v1/ask", json={"question": "parental leave", "session_id": _session()})

    assert response.status_code == 200
    body = response.json()
    assert body["is_fallback"] is True
    assert body["confidence"] == 0.12
    assert body["verified_sources"] == []
    assert body["model_calls"] == 0
    assert "parental leave" in body["answer"]


def test_ask_at_threshold_returns_verified_sources(client, monkeypatch):
    doc = Document(page_content="A" * 400, metadata={"source": "/tmp/hr policy.pdf", "page": 3})
    monkeypatch.setattr(confidence, "score_retrieval_confidence", lambda _vs, _q: 0.13)
    monkeypatch.setattr(pipeline, "shared_chat_model", lambda *_a: _Model("Twenty days of annual leave. Pets welcome."))
    monkeypatch.setattr(citation_verifier, "get_llm", lambda: _Model('{"1": [1], "2": []}'))

    response = client.post("/v1/ask", json={"question": "annual leave", "session_id": _session([doc])})

    assert response.status_code == 200
    body = response.json()
    assert body["is_fallback"] is False
    assert body["answer"] == "Twenty days of annual leave. Pets welcome."
    assert body["verified_sources"][0]["source"] == "hr policy.pdf"
    assert body["verified_sources"][0]["page"] == 3
    assert len(body["verified_sources"][0]["content"]) == 300
    assert body["unsupported_claims"] == ["Pets welcome."]
    assert body["model_calls"] == 2
    assert set(body["timings_ms"]) == {"setup", "gate", "retrieval", "generation", "citations", "total"}


def test_ingest_indexes_pdf_and_lists_it(client, monkeypatch):
    chunks = [Document(page_content="leave policy " * 10, metadata={"page": 1, "source": "my notes.pdf"})]

    def fake_load(upload):
        assert upload.read() == b"%PDF-1.4" and upload.name == "my notes.pdf"
        return chunks

    monkeypatch.setattr(ingest, "load_and_split_pdf", fake_load)
    monkeypatch.setattr(vectorstore, "build_vectorstore", lambda _chunks: object())
    monkeypatch.setattr(pipeline, "shared_chat_model", lambda *_a: _Model("ok"))

    response = client.post(
        "/v1/ingest",
        files={"file": ("my notes.pdf", b"%PDF-1.4", "application/pdf")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["chunks"] == 1
    session_id = body["session_id"]

    listed = client.get("/v1/documents", params={"session_id": session_id})
    assert listed.status_code == 200
    assert listed.json() == [{"name": "my notes.pdf", "chunks": 1, "session_id": session_id}]


def test_ingest_rejects_non_pdf(client):
    response = client.post("/v1/ingest", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 400


def test_ingest_unreadable_pdf_is_422(client, monkeypatch):
    def fake_load(_path):
        raise ValueError("Could not extract text from this PDF.")

    monkeypatch.setattr(ingest, "load_and_split_pdf", fake_load)
    response = client.post("/v1/ingest", files={"file": ("scan.pdf", b"%PDF-1.4", "application/pdf")})
    assert response.status_code == 422


def test_knowledge_base_missing_is_404(client, monkeypatch):
    monkeypatch.setattr(vectorstore, "load_knowledge_base", lambda: None)
    response = client.post("/v1/ask", json={"question": "leave?", "mode": "kb"})
    assert response.status_code == 404


def test_knowledge_base_ask_builds_a_session(client, monkeypatch):
    class FakeKB:
        def get(self):
            return {
                "documents": ["Annual leave is 20 days."],
                "metadatas": [{"source": "kb_hr_policy.pdf", "page": 1}],
            }

    monkeypatch.setattr(vectorstore, "load_knowledge_base", lambda: FakeKB())
    monkeypatch.setattr(confidence, "score_retrieval_confidence", lambda _vs, _q: 0.4)
    monkeypatch.setattr(pipeline, "shared_chat_model", lambda *_a: _Model("20 days"))
    monkeypatch.setattr(citation_verifier, "get_llm", lambda: _Model('{"1": [1]}'))
    monkeypatch.setattr("src.rag_chain.hybrid_search", lambda _vs, _bm, chunks, _q, top_n: chunks)

    response = client.post("/v1/ask", json={"question": "annual leave", "mode": "kb"})

    assert response.status_code == 200
    assert response.json()["answer"] == "20 days"
    session = _sessions[response.json()["session_id"]]
    assert session.mode == "kb"
    assert len(session.index.chunks) == 1


def test_doc_to_source_defaults_missing_metadata():
    doc = Document(page_content="x" * 10, metadata={})
    source = _doc_to_source(doc)
    assert source.source == "unknown"
    assert source.page == 0
    assert source.content == "x" * 10

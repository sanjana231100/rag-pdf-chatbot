"""Regression tests for session isolation, citation checks and fusion keys."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from streamlit.testing.v1 import AppTest

import api.main as api
from src import citation_verifier, rag_chain, vectorstore
from src.hybrid_retriever import build_bm25_index, hybrid_search, reciprocal_rank_fusion
from src.ingest import load_and_split_pdf

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PDF = ROOT / "data" / "knowledge_base" / "kb_hr_policy.pdf"
ANSWER = "Employees receive twenty days of paid annual leave."


def _chunks(owner):
    topics = ["budget", "hiring", "travel", "security", "payroll", "training"]
    return [
        Document(page_content=f"{owner} private notes about {topic} planning.", metadata={"source": "notes.pdf", "page": i + 1})
        for i, topic in enumerate(topics)
    ]


@pytest.fixture
def local_index(monkeypatch, tmp_path):
    """Real Chroma with a deterministic embedder and a scripted chat model."""
    embedder = DeterministicFakeEmbedding(size=16)
    monkeypatch.setattr(vectorstore, "get_embedder", lambda: embedder)
    monkeypatch.setattr(vectorstore, "CHROMA_DIR", str(tmp_path / "uploads"), raising=False)
    monkeypatch.setattr(vectorstore, "KB_CHROMA_DIR", str(tmp_path / "kb"))
    monkeypatch.setattr(rag_chain, "ChatGroq", lambda **_kw: FakeListChatModel(responses=[ANSWER] * 50))
    monkeypatch.setattr("src.confidence.score_retrieval_confidence", lambda _vs, _q: 0.9)
    monkeypatch.setattr(api, "score_retrieval_confidence", lambda _vs, _q: 0.9)
    monkeypatch.setattr(citation_verifier, "get_llm", lambda: _Judge("NO"))
    rag_chain.store.clear()
    api._sessions.clear()
    yield embedder
    rag_chain.store.clear()
    api._sessions.clear()


def _seed_kb(embedder):
    Chroma.from_documents(
        documents=_chunks("handbook"),
        embedding=embedder,
        collection_name=vectorstore.KB_COLLECTION,
        persist_directory=vectorstore.KB_CHROMA_DIR,
    )


class _Judge:
    def __init__(self, reply=None, needle=None):
        self.reply = reply
        self.needle = needle
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        if self.needle is not None:
            passage = prompt.split("Source passage:")[1]
            content = "YES" if self.needle in passage else "NO"
        else:
            content = self.reply
        return type("Reply", (), {"content": content})()


# Session isolation


def _stored(store):
    return [d.page_content for d in store.similarity_search("notes", k=50)]


def test_each_upload_gets_its_own_index(local_index):
    first = vectorstore.build_vectorstore(_chunks("alice"))
    second = vectorstore.build_vectorstore(_chunks("bob"))

    assert all(t.startswith("alice") for t in _stored(first))
    assert all(t.startswith("bob") for t in _stored(second))
    assert len(_stored(first)) == len(_stored(second)) == 6


def _ingest(client, monkeypatch, owner, name="notes.pdf"):
    monkeypatch.setattr(api, "load_and_split_pdf", lambda _path: _chunks(owner))
    response = client.post("/v1/ingest", files={"file": (name, b"%PDF-1.4", "application/pdf")})
    assert response.status_code == 200
    return response.json()["session_id"]


def _sources(body):
    return [s["content"] for s in body["verified_sources"] + body["unverified_sources"]]


def test_api_uploads_with_same_name_stay_separate(local_index, monkeypatch):
    client = TestClient(api.app)
    alice = _ingest(client, monkeypatch, "alice")
    bob = _ingest(client, monkeypatch, "bob")

    assert alice != bob
    assert "notes" not in alice and len(alice) >= 32

    body = client.post("/v1/ask", json={"question": "budget planning", "session_id": alice}).json()
    assert _sources(body) and all(s.startswith("alice") for s in _sources(body))
    assert bob not in rag_chain.store or not rag_chain.store[bob].messages


def test_api_document_list_does_not_expose_other_sessions(local_index, monkeypatch):
    client = TestClient(api.app)
    alice = _ingest(client, monkeypatch, "alice")
    _ingest(client, monkeypatch, "bob", name="bob-secret.pdf")

    assert client.get("/v1/documents").json() == []
    mine = client.get("/v1/documents", params={"session_id": alice}).json()
    assert [d["session_id"] for d in mine] == [alice]


def test_api_knowledge_base_visitors_get_separate_history(local_index):
    _seed_kb(local_index)
    client = TestClient(api.app)
    ask = {"question": "budget planning", "mode": "kb"}

    first = client.post("/v1/ask", json=ask).json()["session_id"]
    second = client.post("/v1/ask", json=ask).json()["session_id"]

    assert first != second and len(first) >= 32
    assert len(rag_chain.store[first].messages) == 2
    again = client.post("/v1/ask", json={**ask, "session_id": first}).json()
    assert again["session_id"] == first
    assert len(rag_chain.store[first].messages) == 4


def test_api_knowledge_base_mode_keeps_upload_session(local_index, monkeypatch):
    _seed_kb(local_index)
    client = TestClient(api.app)
    alice = _ingest(client, monkeypatch, "alice")

    client.post("/v1/ask", json={"question": "budget", "mode": "kb", "session_id": alice})
    body = client.post("/v1/ask", json={"question": "budget", "session_id": alice}).json()
    assert _sources(body) and all(s.startswith("alice") for s in _sources(body))


def test_knowledge_base_is_read_only(local_index):
    _seed_kb(local_index)
    kb = vectorstore.load_knowledge_base()

    for method in ("add_documents", "add_texts", "delete", "delete_collection", "update_document"):
        assert not hasattr(kb, method)
    vectorstore.build_vectorstore(_chunks("alice"))
    assert len(kb.get()["documents"]) == 6
    assert all(t.startswith("handbook") for t in _stored(kb))


def _app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()


def _ask_app(at, question="budget planning"):
    at.chat_input[0].set_value(question).run()
    assert not at.exception
    return at


def test_app_knowledge_base_visitors_get_separate_history(local_index):
    _seed_kb(local_index)
    visitors = [_app(), _app()]
    for at in visitors:
        at.radio[0].set_value(at.radio[0].options[1]).run()
        _ask_app(at)

    assert len(rag_chain.store) == 2
    assert "knowledge_base" not in rag_chain.store
    assert all(len(h.messages) == 2 for h in rag_chain.store.values())


def test_app_uploads_with_same_name_stay_separate(local_index, monkeypatch):
    monkeypatch.setattr("src.ingest.load_and_split_pdf", lambda f: _chunks(f.read().decode()))
    visitors = []
    for owner in ("alice", "bob"):
        at = _app()
        at.file_uploader[0].upload("notes.pdf", owner.encode(), "application/pdf").run()
        visitors.append(_ask_app(at))

    assert len(rag_chain.store) == 2
    entry = visitors[0].session_state["source_history"][0]
    docs = entry["verified"] + entry["unverified"]
    assert docs and all(d.page_content.startswith("alice") for d in docs)


def test_app_reindexes_new_content_under_same_name(local_index, monkeypatch):
    monkeypatch.setattr("src.ingest.load_and_split_pdf", lambda f: _chunks(f.read().decode()))
    at = _app()
    at.file_uploader[0].upload("notes.pdf", b"alice", "application/pdf").run()
    at.file_uploader[0].set_value(("notes.pdf", b"carol", "application/pdf")).run()

    assert all(c.page_content.startswith("carol") for c in at.session_state["chunks"])


def test_app_shows_unverified_sources_when_none_verified(local_index):
    _seed_kb(local_index)
    at = _app()
    at.radio[0].set_value(at.radio[0].options[1]).run()
    _ask_app(at)

    assert any("Unverified sources" in e.label for e in at.expander)


# Citation checks


def test_judge_error_leaves_source_unverified(monkeypatch):
    class Broken:
        def invoke(self, _prompt):
            raise RuntimeError("judge down")

    monkeypatch.setattr(citation_verifier, "get_llm", lambda: Broken())
    doc = Document(page_content="Annual leave is 20 days.")
    result = citation_verifier.verify_sources(ANSWER, [doc])

    assert result["verified_sources"] == []
    assert result["unverified_sources"] == [doc]
    assert result["verification_rate"] == 0.0


def test_judge_setup_error_leaves_source_unverified(monkeypatch):
    def broken():
        raise RuntimeError("no client")

    monkeypatch.setattr(citation_verifier, "get_llm", broken)
    doc = Document(page_content="Annual leave is 20 days.")
    assert citation_verifier.verify_sources(ANSWER, [doc])["unverified_sources"] == [doc]


def test_empty_answer_leaves_source_unverified():
    doc = Document(page_content="Annual leave is 20 days.")
    result = citation_verifier.verify_sources("  ", [doc])
    assert result["verified_sources"] == []
    assert result["unverified_sources"] == [doc]


def test_short_answer_is_checked_by_the_judge(monkeypatch):
    judge = _Judge("NO")
    monkeypatch.setattr(citation_verifier, "get_llm", lambda: judge)
    doc = Document(page_content="Annual leave is 20 days.")

    result = citation_verifier.verify_sources("30 days.", [doc])
    assert len(judge.prompts) == 1
    assert result["unverified_sources"] == [doc]


def test_judge_reads_the_full_chunk(monkeypatch):
    judge = _Judge(needle="NEEDLE-ROW")
    monkeypatch.setattr(citation_verifier, "get_llm", lambda: judge)
    doc = Document(page_content="filler row | 1\n" * 50 + "NEEDLE-ROW | 20 days")

    assert citation_verifier.verify_sources(ANSWER, [doc])["verified_sources"] == [doc]


def test_only_a_clear_yes_counts():
    assert citation_verifier.verify_citation(ANSWER, "text", _Judge("YESTERDAY")) is False


# Fusion keys


def test_fusion_keeps_chunks_with_shared_prefix():
    header = "Table 3. Allowable authenticator types by assurance level and verifier requirements\nLevel | Type | Notes\n"
    first = Document(page_content=header + "AAL1 | password | ok", metadata={"page": 4})
    second = Document(page_content=header + "AAL3 | hardware key | required", metadata={"page": 4})

    fused = reciprocal_rank_fusion([first, second], [(second, 2.0), (first, 1.0)])
    assert len(fused) == 2


def test_fusion_matches_on_chunk_id():
    dense = Document(page_content="same text", metadata={"chunk_id": "a"})
    other = Document(page_content="same text", metadata={"chunk_id": "b"})
    sparse = Document(page_content="same text", metadata={"chunk_id": "a"})

    fused = reciprocal_rank_fusion([other, dense], [(sparse, 1.0)])
    assert [d.metadata["chunk_id"] for d in fused] == ["a", "b"]


@pytest.mark.parametrize("table_aware", [False, True])
def test_ingested_chunks_have_stable_unique_ids(table_aware):
    ids = [c.metadata.get("chunk_id") for c in load_and_split_pdf(str(SAMPLE_PDF), table_aware=table_aware)]
    again = [c.metadata.get("chunk_id") for c in load_and_split_pdf(str(SAMPLE_PDF), table_aware=table_aware)]

    assert all(ids) and len(set(ids)) == len(ids)
    assert ids == again


def test_fusion_merges_the_same_chunk_across_chroma(local_index):
    chunks = load_and_split_pdf(str(SAMPLE_PDF), table_aware=False)
    store = vectorstore.build_vectorstore(chunks)
    fused = hybrid_search(store, build_bm25_index(chunks), chunks, "annual leave", top_n=len(chunks))
    assert len(fused) == len(chunks)

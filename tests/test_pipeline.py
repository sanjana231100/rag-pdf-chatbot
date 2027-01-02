"""Tests for the shared pipeline, session limits and timeouts."""

import json
import threading
from pathlib import Path

import httpx
import langchain_groq
import pytest
import yaml
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

import api.main as api
from src import citation_verifier, confidence, ingest, llm, pipeline, rag_chain, vectorstore
from tests.test_regressions import _app, _ask_app, _chunks, _ingest, _seed_kb, local_index  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]


class Model:
    def __init__(self, reply="Twenty days of leave.", error=None):
        self.reply, self.error, self.calls = reply, error, []

    def invoke(self, messages, timeout=None):
        self.calls.append((messages, timeout))
        if self.error:
            raise self.error
        return AIMessage(content=self.reply)


class Retriever:
    def __init__(self):
        self.queries = []

    def invoke(self, query):
        self.queries.append(query)
        return [Document(page_content="Leave is twenty days.")]


@pytest.fixture
def setup(monkeypatch):
    model, judge, dropped = Model(), Model('{"1": [1]}'), []
    monkeypatch.setattr(pipeline, "shared_chat_model", lambda *_a, **_k: model)
    monkeypatch.setattr(citation_verifier, "get_llm", lambda: judge)
    monkeypatch.setattr(confidence, "score_retrieval_confidence", lambda _vs, _q: 0.9)
    monkeypatch.setattr(vectorstore, "drop_vectorstore", dropped.append)
    monkeypatch.delenv("REQUEST_TIMEOUT_S", raising=False)
    monkeypatch.delenv("LLM_TIMEOUT_S", raising=False)
    return model, judge, dropped


def _index(name="a", shared=False):
    return pipeline.Index(name, [], Retriever(), name, shared)


def test_follow_up_rewrites_and_counts_calls(setup):
    model, _, _ = setup
    session = pipeline.sessions.create(_index(), "personal")
    first = pipeline.answer(session, "leave?")
    assert first["model_calls"] == 2 and "rewrite" not in first["timings_ms"]
    second = pipeline.answer(session, "and that?")
    assert second["model_calls"] == 3 and "rewrite" in second["timings_ms"]
    assert session.index.retriever.queries == ["leave?", model.reply]
    assert all(t == 30.0 for _, t in model.calls)


def test_history_is_bounded(setup):
    session = pipeline.sessions.create(_index(), "personal")
    for _ in range(pipeline.MAX_HISTORY_MESSAGES):
        pipeline.answer(session, "q")
    assert len(rag_chain.store[session.id].messages) == pipeline.MAX_HISTORY_MESSAGES


def test_generation_timeout_is_504_and_leaves_no_history(setup):
    model, _, _ = setup
    model.error = TimeoutError()
    session = pipeline.sessions.create(_index(), "personal")
    response = TestClient(api.app).post("/v1/ask", json={"question": "q", "session_id": session.id})
    assert response.status_code == 504
    assert session.id not in rag_chain.store


def test_failed_first_kb_question_leaves_no_session(setup, monkeypatch):
    setup[0].error = TimeoutError()
    monkeypatch.setattr(pipeline, "knowledge_base", lambda: _index(shared=True))
    assert TestClient(api.app).post("/v1/ask", json={"question": "q", "mode": "kb"}).status_code == 504
    assert len(pipeline.sessions) == 0


def test_citation_timeout_keeps_the_answer(setup):
    setup[1].error = TimeoutError()
    result = pipeline.answer(pipeline.sessions.create(_index(), "personal"), "q")
    assert result["answer"] == "Twenty days of leave."
    assert result["citation_status"] == "timeout" and not result["verified_sources"]


def test_request_deadline_limits_calls(setup, monkeypatch):
    model, _, _ = setup
    monkeypatch.setenv("REQUEST_TIMEOUT_S", "5")
    pipeline.answer(pipeline.sessions.create(_index(), "personal"), "q")
    assert 0 < model.calls[0][1] <= 5

    run = pipeline._Run(5, None)
    run.deadline -= 10
    with pytest.raises(pipeline.PipelineTimeout):
        pipeline._answer(pipeline.sessions.create(_index(), "personal"), "q", run, None)


def test_sessions_expire_and_free_their_index(setup):
    now = [0.0]
    store = pipeline.SessionStore(max_sessions=5, ttl=10, clock=lambda: now[0])
    session = store.create(_index("old"), "personal")
    rag_chain.get_session_history(session.id)
    now[0] = 8
    with store.use(session):
        now[0] = 30
        assert session.id in store
    now[0] = 39
    assert session.id in store
    now[0] = 41
    assert store.get(session.id) is None
    assert setup[2] == ["old"] and session.id not in rag_chain.store


def test_cap_evicts_least_recent_idle_session(setup):
    store = pipeline.SessionStore(max_sessions=2, ttl=100)
    a, b = store.create(_index("a"), "personal"), store.create(_index("b"), "personal")
    with store.use(a):
        pass
    c = store.create(_index("c"), "personal")
    assert b.id not in store and a.id in store and setup[2] == ["b"]
    with store.use(a), store.use(c):
        with pytest.raises(pipeline.SessionsFull):
            store.create(_index("d"), "personal")
    assert "d" in setup[2]


def test_busy_session_and_delete_while_running(setup):
    session = pipeline.sessions.create(_index("x"), "personal")
    with pipeline.sessions.use(session):
        response = TestClient(api.app).post("/v1/ask", json={"question": "q", "session_id": session.id})
        assert response.status_code == 409
        assert pipeline.sessions.delete(session.id)
        assert setup[2] == []
    assert setup[2] == ["x"]


def test_delete_endpoint(local_index, monkeypatch):  # noqa: F811
    client = TestClient(api.app)
    sid = _ingest(client, monkeypatch, "alice")
    client.post("/v1/ask", json={"question": "budget", "session_id": sid})
    assert client.delete(f"/v1/sessions/{sid}").status_code == 204
    assert sid not in rag_chain.store
    assert client.post("/v1/ask", json={"question": "budget", "session_id": sid}).status_code == 404
    assert client.delete(f"/v1/sessions/{sid}").status_code == 404


def test_knowledge_base_is_loaded_once_and_shared(local_index, monkeypatch):  # noqa: F811
    _seed_kb(local_index)
    loads, real = [], vectorstore.load_knowledge_base
    monkeypatch.setattr(vectorstore, "load_knowledge_base", lambda: loads.append(1) or real())
    client = TestClient(api.app)
    ids = [client.post("/v1/ask", json={"question": "budget", "mode": "kb"}).json()["session_id"] for _ in range(3)]
    assert len(loads) == 1
    assert len({id(pipeline.sessions[i].index) for i in ids}) == 1
    client.delete(f"/v1/sessions/{ids[0]}")
    assert client.post("/v1/ask", json={"question": "budget", "mode": "kb", "session_id": ids[1]}).status_code == 200


def test_embedder_loads_once(monkeypatch):
    made = []
    monkeypatch.setattr(vectorstore, "_embedder", None)
    monkeypatch.setattr(vectorstore, "HuggingFaceEmbeddings", lambda **_k: made.append(1) or object())
    threads = [threading.Thread(target=vectorstore.get_embedder) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert made == [1]


def test_groq_client_is_shared_and_gets_the_timeout(monkeypatch):
    seen, real = [], langchain_groq.ChatGroq

    def handle(request):
        seen.append(request.extensions["timeout"]["read"])
        if len(seen) > 1:
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(200, json={
            "id": "1", "object": "chat.completion", "created": 1, "model": json.loads(request.content)["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

    monkeypatch.setattr(llm, "_clients", {})
    monkeypatch.setattr(langchain_groq, "ChatGroq", lambda **kw: real(
        **{**kw, "max_retries": 0}, http_client=httpx.Client(transport=httpx.MockTransport(handle))))
    client = llm.shared_chat_model("m")
    assert llm.shared_chat_model("m") is client
    client.invoke("hi", timeout=7.5)
    assert seen == [7.5]
    with pytest.raises(Exception) as err:
        client.invoke("hi", timeout=1)
    assert llm.is_timeout(err.value)


def test_local_model_stops_at_timeout():
    class Slow:
        def create_chat_completion(self, stream=False, **_kw):
            def gen():
                while True:
                    yield {"choices": [{"delta": {"content": "a"}, "finish_reason": None}]}
            return gen()

    with pytest.raises(TimeoutError):
        llm.LocalChat(model=Slow()).invoke("hi", timeout=0.01)


def test_removing_upload_resets_document_and_conversation(local_index, monkeypatch):  # noqa: F811
    monkeypatch.setattr(ingest, "load_and_split_pdf", lambda f: _chunks(f.read().decode()))
    at = _app()
    at.file_uploader[0].upload("notes.pdf", b"alice", "application/pdf").run()
    _ask_app(at)
    assert len(rag_chain.store) == 1

    at.file_uploader[0].clear().run()
    assert not at.exception
    assert "session_id" not in at.session_state and "chunks" not in at.session_state
    assert at.session_state["messages"] == [] and not at.chat_input
    assert not rag_chain.store and len(pipeline.sessions) == 0


def test_expired_upload_waits_for_reload(local_index, monkeypatch):  # noqa: F811
    monkeypatch.setattr(ingest, "load_and_split_pdf", lambda f: _chunks(f.read().decode()))
    at = _app()
    at.file_uploader[0].upload("notes.pdf", b"alice", "application/pdf").run()
    _ask_app(at)
    pipeline.sessions.clear()
    at.run()
    assert not at.exception and at.warning and not at.chat_input
    at.button[0].click().run()
    assert not at.exception and at.chat_input and at.session_state["messages"] == []


def test_compose_healthcheck_needs_no_curl():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    test = compose["services"]["api"]["healthcheck"]["test"]
    assert test[:3] == ["CMD", "python", "-c"] and "/v1/health" in test[3]


def test_tokenizer_is_thread_safe():
    from concurrent.futures import ThreadPoolExecutor
    from src.hybrid_retriever import tokenize

    texts = [f"employees receiving generously compensated internationalization benefits {i} " * 20 for i in range(8)]
    expected = [tokenize(t) for t in texts]
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(tokenize, texts * 20)) == expected * 20

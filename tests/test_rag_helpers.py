from langchain_core.documents import Document

from src.rag_chain import HybridRetriever, ask, get_session_history, store


def test_ask_returns_answer_and_source_documents():
    class Chain:
        def invoke(self, payload, config=None):
            assert payload == {"input": "How many leave days?"}
            assert config["configurable"]["session_id"] == "session-a"
            return {
                "answer": "20 days",
                "context": [Document(page_content="20 days of annual leave")],
            }

    result = ask(Chain(), "How many leave days?", session_id="session-a")

    assert result["answer"] == "20 days"
    assert result["source_documents"][0].page_content == "20 days of annual leave"


def test_session_history_is_reused():
    store.pop("session-reuse", None)
    store.pop("session-other", None)

    first = get_session_history("session-reuse")
    second = get_session_history("session-reuse")
    other = get_session_history("session-other")

    assert first is second
    assert first is not other


def test_retriever_skips_reranker_by_default(monkeypatch):
    docs = [Document(page_content=f"chunk-{i}") for i in range(8)]

    monkeypatch.setattr("src.rag_chain.reranker_enabled", lambda: False)
    monkeypatch.setattr("src.rag_chain.hybrid_search", lambda *args, **kwargs: docs)

    def boom(*_args, **_kwargs):
        raise AssertionError("reranker should not run when it is off")

    monkeypatch.setattr("src.rag_chain.rerank", boom)

    retriever = HybridRetriever(vectorstore=object(), bm25_index=object(), chunks=docs)
    ranked = retriever.invoke("annual leave")

    assert [doc.page_content for doc in ranked] == [f"chunk-{i}" for i in range(5)]


def test_retriever_reranks_when_enabled(monkeypatch):
    docs = [Document(page_content=f"chunk-{i}") for i in range(8)]
    monkeypatch.setattr("src.rag_chain.reranker_enabled", lambda: True)
    monkeypatch.setattr("src.rag_chain.hybrid_search", lambda *args, **kwargs: docs)
    monkeypatch.setattr("src.rag_chain.rerank", lambda query, candidates, top_k=5: list(reversed(candidates))[:top_k])

    retriever = HybridRetriever(vectorstore=object(), bm25_index=object(), chunks=docs)
    ranked = retriever.invoke("annual leave")

    assert [doc.page_content for doc in ranked] == [f"chunk-{i}" for i in range(7, 2, -1)]

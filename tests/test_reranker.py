from langchain_core.documents import Document

from src.reranker import rerank, reranker_enabled


class _FakeEncoder:
    def __init__(self, scores):
        self.scores = scores
        self.pairs = None

    def predict(self, pairs):
        self.pairs = pairs
        return self.scores


def test_reranker_is_off_unless_the_env_flag_is_set(monkeypatch):
    monkeypatch.delenv("USE_RERANKER", raising=False)
    assert reranker_enabled() is False
    monkeypatch.setenv("USE_RERANKER", "false")
    assert reranker_enabled() is False
    monkeypatch.setenv("USE_RERANKER", "true")
    assert reranker_enabled() is True


def test_empty_candidates_do_not_load_the_model(monkeypatch):
    def boom():
        raise AssertionError("reranker model should not load")

    monkeypatch.setattr("src.reranker.get_reranker", boom)
    assert rerank("query", [], top_k=5) == []


def test_rerank_sorts_by_score_and_cuts_to_top_k(monkeypatch):
    encoder = _FakeEncoder([0.1, 0.9, 0.4])
    monkeypatch.setattr("src.reranker.get_reranker", lambda: encoder)
    docs = [Document(page_content=f"chunk-{i}") for i in range(3)]

    ranked = rerank("parental leave", docs, top_k=2)

    assert encoder.pairs == [("parental leave", "chunk-0"), ("parental leave", "chunk-1"), ("parental leave", "chunk-2")]
    assert [doc.page_content for doc in ranked] == ["chunk-1", "chunk-2"]


def test_rerank_returns_every_doc_when_top_k_is_larger(monkeypatch):
    monkeypatch.setattr("src.reranker.get_reranker", lambda: _FakeEncoder([0.2, 0.8]))
    docs = [Document(page_content="low"), Document(page_content="high")]

    ranked = rerank("q", docs, top_k=10)

    assert [doc.page_content for doc in ranked] == ["high", "low"]

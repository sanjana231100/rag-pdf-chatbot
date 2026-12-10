from langchain_core.documents import Document

from src.confidence import (
    CONFIDENCE_THRESHOLD,
    build_fallback_response,
    score_retrieval_confidence,
    should_fallback,
)


class _Store:
    def __init__(self, rows=None, explode=False):
        self.rows = rows or []
        self.explode = explode

    def similarity_search_with_score(self, query, k=5):
        assert query == "parental leave"
        assert k == 5
        if self.explode:
            raise RuntimeError("chroma down")
        return self.rows


def test_score_normalizes_cosine_distance():
    rows = [
        (Document(page_content="a"), 0.0),
        (Document(page_content="b"), 1.0),
    ]
    # 1 - 0/2 = 1, 1 - 1/2 = 0.5, mean 0.75
    assert score_retrieval_confidence(_Store(rows), "parental leave") == 0.75


def test_score_clamps_to_unit_interval():
    rows = [
        (Document(page_content="a"), -1.0),
        (Document(page_content="b"), 4.0),
    ]
    # negative distance clamps to 1, distance past 2 clamps to 0
    assert score_retrieval_confidence(_Store(rows), "parental leave") == 0.5


def test_score_empty_results_is_zero():
    assert score_retrieval_confidence(_Store([]), "parental leave") == 0.0


def test_score_search_errors_return_half():
    assert score_retrieval_confidence(_Store(explode=True), "parental leave") == 0.5


def test_fallback_threshold_is_exclusive():
    assert CONFIDENCE_THRESHOLD == 0.20
    assert should_fallback(0.0) is True
    assert should_fallback(0.199) is True
    assert should_fallback(0.20) is False
    assert should_fallback(0.75) is False


def test_fallback_response_names_the_question():
    response = build_fallback_response("parental leave", 0.15)

    assert response["is_fallback"] is True
    assert response["confidence"] == 0.15
    assert response["source_documents"] == []
    assert "parental leave" in response["answer"]
    assert "15%" in response["answer"]

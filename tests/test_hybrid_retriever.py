from langchain_core.documents import Document

from src.hybrid_retriever import (
    KEEP_WHOLE_IDS,
    bm25_search,
    build_bm25_index,
    hybrid_search,
    reciprocal_rank_fusion,
    tokenize,
)


def _doc(text, **meta):
    return Document(page_content=text, metadata=meta)


LEAVE = _doc("Annual leave is twenty days for full-time employees.", name="leave")
LUNCH = _doc("The cafeteria serves lunch on weekdays.", name="lunch")
SICK = _doc("Sick leave requires a medical certificate after three days.", name="sick")
ETCH = _doc("Tool ETCH-07 is locked after alarm E-104.", name="etch")
BAKE = _doc("The oven uses tool ETCH and code 07 separately.", name="bake")


def test_tokenize_stems_and_strips_punctuation():
    assert tokenize("Cells,") == ["cell"]
    assert tokenize("ERROR-404.") == ["error", "404"]
    assert tokenize("running employees") == ["run", "employe"]
    assert KEEP_WHOLE_IDS is False
    assert tokenize("ETCH-07") == ["etch", "07"]


def test_tokenize_can_keep_whole_identifiers():
    tokens = tokenize("Check ETCH-07 and MQRC_NOT_AUTHORIZED.", keep_whole_ids=True)
    assert "etch" in tokens
    assert "07" in tokens
    assert "etch-07" in tokens
    assert "mqrc_not_authorized" in tokens
    assert tokenize("CVE-2017-3156", keep_whole_ids=True)[-1] == "cve-2017-3156"
    assert tokenize("version 4.1.1.1", keep_whole_ids=True)[-1] == "4.1.1.1"


def test_bm25_ranks_keyword_match_first():
    chunks = [LUNCH, LEAVE, SICK]
    index = build_bm25_index(chunks)

    results = bm25_search(index, chunks, "annual leave days", k=3)

    assert results
    assert results[0][0].metadata["name"] == "leave"
    assert results[0][1] > 0
    assert all(score > 0 for _doc, score in results)


def test_bm25_whole_id_prefers_the_unsplit_identifier():
    fillers = [_doc(f"Unrelated handbook sentence {i} about lunch.", name=f"fill-{i}") for i in range(8)]
    chunks = fillers + [BAKE, ETCH]
    index = build_bm25_index(chunks, keep_whole_ids=True)

    results = bm25_search(index, chunks, "ETCH-07", k=2, keep_whole_ids=True)

    assert results
    assert results[0][0].metadata["name"] == "etch"


def test_bm25_drops_zero_score_chunks():
    chunks = [LUNCH, LEAVE]
    index = build_bm25_index(chunks)

    assert bm25_search(index, chunks, "???", k=5) == []
    assert bm25_search(index, chunks, "quantum payroll", k=5) == []


def test_rrf_boosts_docs_in_both_lists_and_respects_top_n():
    semantic = [LUNCH, LEAVE, SICK]
    bm25 = [(LEAVE, 3.2)]

    fused = reciprocal_rank_fusion(semantic, bm25, k=60, top_n=2)

    # leave: semantic rank 1 -> 1/62, bm25 rank 0 -> 1/61
    # lunch: semantic rank 0 -> 1/61
    assert [doc.metadata["name"] for doc in fused] == ["leave", "lunch"]


def test_rrf_collapses_docs_with_the_same_hundred_char_prefix():
    shared = "A" * 100
    first = _doc(shared + " unique-one", id=1)
    second = _doc(shared + " unique-two", id=2)

    fused = reciprocal_rank_fusion([first], [(second, 1.0)], top_n=5)

    assert len(fused) == 1
    assert fused[0].metadata["id"] == 2


def test_hybrid_search_fuses_dense_and_bm25():
    chunks = [LUNCH, LEAVE, SICK]

    class FakeVectorStore:
        def similarity_search(self, query, k=20):
            assert query == "annual leave days"
            assert k == 3
            return [LUNCH, LEAVE, SICK]

    fused = hybrid_search(
        FakeVectorStore(),
        build_bm25_index(chunks),
        chunks,
        "annual leave days",
        top_n=3,
    )

    assert [doc.metadata["name"] for doc in fused][0] == "leave"
    assert {doc.metadata["name"] for doc in fused} == {"leave", "lunch", "sick"}

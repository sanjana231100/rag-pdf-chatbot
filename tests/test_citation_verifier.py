import pytest
from langchain_core.documents import Document

from src.citation_verifier import answer_claims, extract_claims, verify_citation, verify_sources


class _Response:
    def __init__(self, content):
        self.content = content


class _LLM:
    def __init__(self, content):
        self.content = content
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return _Response(self.content)


def test_extract_claims_drops_short_sentences():
    answer = "Too short. Employees receive twenty days of paid annual leave. Sick leave is ten days."
    assert extract_claims(answer) == [
        "Employees receive twenty days of paid annual leave.",
        "Sick leave is ten days.",
    ]


def test_extract_claims_keeps_a_long_unstripped_answer():
    answer = "There is no sentence break but this answer is long enough"
    assert extract_claims(answer) == [answer]


def test_extract_claims_empty():
    assert extract_claims("   ") == []
    assert extract_claims("Short only.") == []


def test_verify_citation_reads_yes_or_no():
    assert verify_citation("Employees get twenty days of leave.", "twenty days", _LLM("YES")) is True
    assert verify_citation("Employees get twenty days of leave.", "unrelated", _LLM("  no.")) is False
    assert verify_citation("Employees get twenty days of leave.", "twenty days", _LLM("yes, the passage supports it")) is True


def test_answer_claims_keeps_short_claims_and_list_items():
    assert answer_claims("No. Leave is paid.\n- 20 days a year\n2. Carry over 10") == [
        "No. Leave is paid.", "20 days a year", "Carry over 10"]
    assert answer_claims("   ") == []


def test_verify_sources_splits_supported_and_unsupported(monkeypatch):
    judge = _LLM('```json\n{"1": [2]}\n```')
    monkeypatch.setattr("src.citation_verifier.get_llm", lambda: judge)
    supported = Document(page_content="Annual leave is 20 days.", metadata={"source": "a.pdf"})
    unsupported = Document(page_content="The cafeteria is on the third floor.", metadata={"source": "b.pdf"})

    result = verify_sources("Employees receive twenty days of paid annual leave each year.", [unsupported, supported])

    assert result["verified_sources"] == [supported]
    assert result["unverified_sources"] == [unsupported]
    assert result["verification_rate"] == 0.5
    assert result["status"] == "ok"


def test_verify_sources_checks_every_claim_in_one_call():
    judge = _LLM('{"1": [1], "2": [], "3": ["2"], "4": [1, 2]}')
    docs = [Document(page_content="one"), Document(page_content="two")]
    answer = "Leave is paid. Parking is free. Lunch is at noon. Desks are shared."

    result = verify_sources(answer, docs, llm=judge)

    assert len(judge.prompts) == 1 and "4. Desks are shared." in judge.prompts[0]
    assert result["unsupported_claims"] == ["Parking is free."]
    assert result["claims"][3]["sources"] == [0, 1]


def test_verify_sources_limits_claims():
    judge = _LLM('{"1": []}')
    doc = Document(page_content="context")
    result = verify_sources("First claim here. Second claim here. Third claim here.", [doc], max_claims=2, llm=judge)

    assert "Third claim" not in judge.prompts[0]
    assert result["unchecked_claims"] == 1
    assert result["unsupported_claims"] == ["First claim here.", "Second claim here."]


@pytest.mark.parametrize("reply", ["YES", "", "{not json}", '{"1": "yes"}', '{"1": [true]}', '{"9": [1]}'])
def test_malformed_reply_verifies_nothing(reply):
    doc = Document(page_content="context")
    result = verify_sources("Some claim here.", [doc], llm=_LLM(reply))
    assert result["unverified_sources"] == [doc] and result["status"] == "error"


def test_unknown_source_numbers_are_ignored():
    doc = Document(page_content="context")
    result = verify_sources("Some claim here.", [doc], llm=_LLM('{"1": [0, 7]}'))
    assert result["verified_sources"] == [] and result["unsupported_claims"] == ["Some claim here."]


def test_missing_sources_or_answer_skips_the_llm(monkeypatch):
    def boom():
        raise AssertionError("llm should not be constructed")

    monkeypatch.setattr("src.citation_verifier.get_llm", boom)
    docs = [Document(page_content="Annual leave is twenty days for employees.")]

    assert verify_sources("answer", [])["verification_rate"] == 1.0
    assert verify_sources("", docs)["unverified_sources"] == docs

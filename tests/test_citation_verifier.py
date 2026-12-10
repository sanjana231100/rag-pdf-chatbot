from langchain_core.documents import Document

from src.citation_verifier import extract_claims, verify_citation, verify_sources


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


def test_verify_sources_splits_supported_and_unsupported(monkeypatch):
    answers = iter(["NO", "YES"])

    class Scripted:
        def invoke(self, prompt):
            return _Response(next(answers))

    monkeypatch.setattr("src.citation_verifier.get_llm", lambda: Scripted())
    supported = Document(page_content="Annual leave is 20 days.", metadata={"source": "a.pdf"})
    unsupported = Document(page_content="The cafeteria is on the third floor.", metadata={"source": "b.pdf"})
    answer = "Employees receive twenty days of paid annual leave each year."

    result = verify_sources(answer, [unsupported, supported], max_claims=3)

    assert result["verified_sources"] == [supported]
    assert result["unverified_sources"] == [unsupported]
    assert result["verification_rate"] == 0.5


def test_verify_sources_stops_after_the_first_supporting_claim(monkeypatch):
    calls = {"n": 0}

    class Scripted:
        def invoke(self, prompt):
            calls["n"] += 1
            return _Response("YES")

    monkeypatch.setattr("src.citation_verifier.get_llm", lambda: Scripted())
    doc = Document(page_content="Annual leave is 20 days and sick leave is 10 days for staff members.")
    answer = (
        "Employees receive twenty days of paid annual leave. "
        "Sick leave entitlement is ten days per year. "
        "Overtime is paid at one and a half times."
    )

    result = verify_sources(answer, [doc])

    assert result["verified_sources"] == [doc]
    assert calls["n"] == 1


def test_verify_sources_limits_claims(monkeypatch):
    seen = []

    class Scripted:
        def invoke(self, prompt):
            seen.append(prompt)
            return _Response("NO")

    monkeypatch.setattr("src.citation_verifier.get_llm", lambda: Scripted())
    doc = Document(page_content="context " * 30)
    answer = (
        "Employees receive twenty days of paid annual leave. "
        "Sick leave entitlement is ten days per year. "
        "Overtime is paid at one and a half times. "
        "Salary reviews happen every January for all staff."
    )

    result = verify_sources(answer, [doc], max_claims=2)

    assert result["unverified_sources"] == [doc]
    assert result["verification_rate"] == 0.0
    assert len(seen) == 2
    assert "Salary reviews happen every January for all staff." not in seen[0]
    assert "Salary reviews happen every January for all staff." not in seen[1]


def test_missing_sources_or_answer_skips_the_llm(monkeypatch):
    def boom():
        raise AssertionError("llm should not be constructed")

    monkeypatch.setattr("src.citation_verifier.get_llm", boom)
    docs = [Document(page_content="Annual leave is twenty days for employees.")]

    assert verify_sources("answer", [])["verification_rate"] == 1.0
    assert verify_sources("", docs)["verified_sources"] == docs


def test_short_answer_is_returned_without_claim_checks(monkeypatch):
    calls = {"n": 0}

    class _Idle:
        def invoke(self, _prompt):
            calls["n"] += 1
            return _Response("NO")

    monkeypatch.setattr("src.citation_verifier.get_llm", lambda: _Idle())
    docs = [Document(page_content="Annual leave is twenty days for employees.")]

    result = verify_sources("Too short.", docs)

    assert result["verified_sources"] == docs
    assert result["verification_rate"] == 1.0
    assert calls["n"] == 0


def test_verifier_exception_counts_the_source_as_supported(monkeypatch):
    class Exploding:
        def invoke(self, _prompt):
            raise RuntimeError("groq down")

    monkeypatch.setattr("src.citation_verifier.get_llm", lambda: Exploding())
    doc = Document(page_content="Annual leave is twenty days for full-time employees.")
    answer = "Employees receive twenty days of paid annual leave."

    result = verify_sources(answer, [doc])

    assert result["verified_sources"] == [doc]
    assert result["unverified_sources"] == []
    assert result["verification_rate"] == 1.0

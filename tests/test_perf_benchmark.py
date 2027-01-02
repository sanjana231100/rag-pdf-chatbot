import json

from langchain_core.documents import Document

from eval import perf_benchmark as pb
from src.citation_verifier import verify_citation, verify_sources


class Stub:
    def invoke(self, prompt):
        return type("R", (), {"content": pb.stub_reply(pb.call_kind(prompt), prompt)})()


def test_stub_gives_both_check_styles_the_same_verdicts():
    docs = [Document(page_content="Parking.\n\nMore."), Document(page_content="Annual leave is 20 days.")]
    result = verify_sources(pb.STUB_ANSWER, docs, llm=Stub())
    assert result["verified_sources"] == [docs[1]] and len(result["unsupported_claims"]) == 2
    first = pb.STUB_ANSWER.split(". ")[0]
    assert verify_citation(first, docs[1].page_content, Stub())
    assert not verify_citation(first, docs[0].page_content, Stub())
    assert pb.stub_reply("generation", "hi") == pb.STUB_ANSWER
    json.dumps(pb.stats([1.0, 2.0]))

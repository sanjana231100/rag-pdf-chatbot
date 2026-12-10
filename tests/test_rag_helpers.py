from langchain_core.documents import Document

from src.rag_chain import ask, get_session_history, store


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

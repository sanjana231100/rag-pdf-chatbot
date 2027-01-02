import pytest
from langchain_core.documents import Document

from src.ingest import load_and_split_pdf


class _Loader:
    def __init__(self, pages):
        self._pages = pages

    def load(self):
        return self._pages


def _patch_loader(monkeypatch, pages):
    def factory(_path):
        return _Loader(pages)

    monkeypatch.setattr("src.ingest.PyPDFLoader", factory)


def test_long_text_is_split_with_overlap(monkeypatch):
    sentence = "Employees receive twenty days of paid annual leave each calendar year. "
    pages = [Document(page_content=sentence * 40, metadata={"page": 0, "source": "policy.pdf"})]
    _patch_loader(monkeypatch, pages)

    chunks = load_and_split_pdf("policy.pdf")

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 500 for chunk in chunks)
    assert all(chunk.metadata["page"] == 1 for chunk in chunks)
    # Overlap is 50 characters, snapped to the ". " separator.
    assert chunks[0].page_content[-40:] in chunks[1].page_content or chunks[1].page_content[:40] in chunks[0].page_content


def test_page_numbers_are_one_indexed(monkeypatch):
    pages = [
        Document(page_content="A" * 80, metadata={"page": 0, "source": "policy.pdf"}),
        Document(page_content="B" * 80, metadata={"page": 4, "source": "policy.pdf"}),
        Document(page_content="C" * 80, metadata={"source": "policy.pdf"}),
    ]
    _patch_loader(monkeypatch, pages)

    chunks = load_and_split_pdf("policy.pdf")
    pages_out = [chunk.metadata["page"] for chunk in chunks]

    assert pages_out == [1, 5, 1]


def test_short_extract_raises(monkeypatch):
    pages = [Document(page_content="   too short   ", metadata={"page": 0})]
    _patch_loader(monkeypatch, pages)

    with pytest.raises(ValueError, match="Could not extract text"):
        load_and_split_pdf("scan.pdf")


def test_empty_pdf_raises(monkeypatch):
    _patch_loader(monkeypatch, [])

    with pytest.raises(ValueError, match="Could not extract text"):
        load_and_split_pdf("empty.pdf")


def test_file_like_source_is_read_in_memory(monkeypatch):
    import io
    import tempfile
    from pathlib import Path

    def no_disk(*_a, **_k):
        raise AssertionError("uploads must stay in memory")

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", no_disk)
    path = Path(__file__).resolve().parents[1] / "data" / "knowledge_base" / "kb_hr_policy.pdf"
    for table_aware in (False, True):
        upload = io.BytesIO(path.read_bytes())
        upload.name = "mine.pdf"
        chunks = load_and_split_pdf(upload, table_aware=table_aware)
        on_disk = load_and_split_pdf(str(path), table_aware=table_aware)
        assert [c.page_content for c in chunks] == [c.page_content for c in on_disk]
        assert chunks[0].metadata["source"] == "mine.pdf" and chunks[0].metadata["page"] == 1


@pytest.mark.parametrize("table_aware", [False, True])
def test_corrupt_upload_is_a_value_error(table_aware):
    import io

    with pytest.raises(ValueError, match="Could not read"):
        load_and_split_pdf(io.BytesIO(b"not a pdf"), table_aware=table_aware)

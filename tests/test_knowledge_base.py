import os
import tempfile
from pathlib import Path

from langchain_core.documents import Document

from scripts.seed_knowledge_base import index_is_ready, seed
from src.ingest import load_and_split_pdf
from src.vectorstore import resolve_persist_dir


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PDF = ROOT / "data" / "knowledge_base" / "kb_hr_policy.pdf"


def test_persist_dir_prefers_env(monkeypatch):
    monkeypatch.setenv("KB_CHROMA_DIR", "/custom/kb")
    assert resolve_persist_dir("KB_CHROMA_DIR", "chroma_kb") == "/custom/kb"


def test_persist_dir_uses_data_when_writable(monkeypatch):
    monkeypatch.delenv("KB_CHROMA_DIR", raising=False)
    monkeypatch.setattr("src.vectorstore._dir_writable", lambda path: path == "/data")
    assert resolve_persist_dir("KB_CHROMA_DIR", "chroma_kb") == "/data/chroma_kb"


def test_persist_dir_uses_home_for_the_space_user(monkeypatch):
    monkeypatch.delenv("CHROMA_DIR", raising=False)
    monkeypatch.setenv("HOME", "/home/user")
    monkeypatch.setattr("src.vectorstore._dir_writable", lambda path: path == "/home/user")
    assert resolve_persist_dir("CHROMA_DIR", "chroma_db") == "/home/user/chroma_db"


def test_persist_dir_falls_back_to_tmp(monkeypatch):
    monkeypatch.delenv("CHROMA_DIR", raising=False)
    monkeypatch.setattr("src.vectorstore._dir_writable", lambda _path: False)
    assert resolve_persist_dir("CHROMA_DIR", "chroma_db") == os.path.join(tempfile.gettempdir(), "chroma_db")


def test_empty_sqlite_is_not_ready(tmp_path):
    kb = tmp_path / "chroma_kb"
    kb.mkdir()
    (kb / "chroma.sqlite3").write_bytes(b"")
    assert index_is_ready(str(kb)) is False


def test_seed_skips_when_the_index_exists(monkeypatch, tmp_path):
    kb = tmp_path / "chroma_kb"
    kb.mkdir()
    (kb / "chroma.sqlite3").write_bytes(b"present")
    monkeypatch.setattr("scripts.seed_knowledge_base.KB_CHROMA_DIR", str(kb))

    def boom(*_args, **_kwargs):
        raise AssertionError("should not embed an existing index")

    monkeypatch.setattr("scripts.seed_knowledge_base.Chroma.from_documents", boom)
    monkeypatch.setattr("scripts.seed_knowledge_base.get_embedder", boom)
    assert seed() is True


def test_seed_writes_the_shared_collection(monkeypatch, tmp_path):
    kb = tmp_path / "chroma_kb"
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.pdf").write_bytes(b"%PDF")
    monkeypatch.setattr("scripts.seed_knowledge_base.KB_CHROMA_DIR", str(kb))
    monkeypatch.setattr("scripts.seed_knowledge_base.KB_DIR", str(docs))
    seen = {}

    def fake_load(path):
        seen["path"] = path
        return [Document(page_content="Annual leave is twenty days for full-time employees.", metadata={"page": 1})]

    class FakeChroma:
        @staticmethod
        def from_documents(documents, embedding, collection_name, persist_directory):
            seen["documents"] = documents
            seen["embedding"] = embedding
            seen["collection"] = collection_name
            seen["directory"] = persist_directory
            os.makedirs(persist_directory, exist_ok=True)
            with open(os.path.join(persist_directory, "chroma.sqlite3"), "wb") as handle:
                handle.write(b"index")
            return object()

    monkeypatch.setattr("scripts.seed_knowledge_base.load_and_split_pdf", fake_load)
    monkeypatch.setattr("scripts.seed_knowledge_base.Chroma", FakeChroma)
    monkeypatch.setattr("scripts.seed_knowledge_base.get_embedder", lambda: "local-embedder")

    assert seed() is True
    assert seen["path"].endswith("policy.pdf")
    assert seen["collection"] == "knowledge_base"
    assert seen["directory"] == str(kb)
    assert seen["embedding"] == "local-embedder"
    assert len(seen["documents"]) == 1


def test_seed_fails_when_no_pdfs_are_present(monkeypatch, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    kb = tmp_path / "missing"
    monkeypatch.setattr("scripts.seed_knowledge_base.KB_DIR", str(empty))
    monkeypatch.setattr("scripts.seed_knowledge_base.KB_CHROMA_DIR", str(kb))

    def boom(*_args, **_kwargs):
        raise AssertionError("should not embed without a pdf")

    monkeypatch.setattr("scripts.seed_knowledge_base.get_embedder", boom)
    assert seed() is False


def test_sample_handbook_extracts_text_offline():
    chunks = load_and_split_pdf(str(SAMPLE_PDF))
    text = " ".join(chunk.page_content for chunk in chunks).lower()
    assert chunks
    assert "annual leave" in text
    assert "techcorp" in text

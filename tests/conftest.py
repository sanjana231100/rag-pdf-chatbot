import os
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Set before test modules import Hugging Face / Groq clients.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("GROQ_API_KEY", "test-key-not-used")
os.environ["LLM_BACKEND"] = "groq"

import pytest


def _refuse_network(*_args, **_kwargs):
    raise RuntimeError("network disabled in tests")


class _BlockedSocket(socket.socket):
    def connect(self, address):
        raise RuntimeError(f"network disabled in tests: {address}")

    def connect_ex(self, address):
        raise RuntimeError(f"network disabled in tests: {address}")


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    monkeypatch.setattr(socket, "socket", _BlockedSocket)
    monkeypatch.setattr(socket, "create_connection", _refuse_network)


@pytest.fixture(autouse=True)
def fresh_pipeline_state():
    from src import pipeline

    pipeline.sessions.clear()
    pipeline.reset_knowledge_base()
    yield
    pipeline.sessions.clear()
    pipeline.reset_knowledge_base()

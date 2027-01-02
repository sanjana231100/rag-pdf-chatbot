"""
The request path shared by the Streamlit app and the API: indexing, the
confidence gate, retrieval, generation and citation checks, with per-stage
timings and a deadline for the whole request.
"""

import logging
import os
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field

from langchain_core.documents import Document

from src import citation_verifier, confidence, ingest, rag_chain, vectorstore
from src.hybrid_retriever import build_bm25_index
from src.llm import backend_name, env_number, is_timeout, shared_chat_model

log = logging.getLogger("rag.pipeline")
if not log.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False

# Earlier turns sent to the model. Older ones are dropped from the session.
MAX_HISTORY_MESSAGES = 20


class PipelineTimeout(Exception):
    pass


class SessionBusy(Exception):
    pass


class SessionsFull(Exception):
    pass


class SessionClosed(Exception):
    pass


def request_timeout():
    return env_number("REQUEST_TIMEOUT_S", 180.0 if backend_name() == "local" else 60.0)


def call_timeout():
    return env_number("LLM_TIMEOUT_S", 120.0 if backend_name() == "local" else 30.0)


@dataclass
class Index:
    """An indexed document. The knowledge base index is shared by all sessions."""
    vectorstore: object
    chunks: list
    retriever: object
    name: str
    shared: bool = False

    def close(self):
        if not self.shared:
            vectorstore.drop_vectorstore(self.vectorstore)


def _index(store, chunks, name, shared=False):
    retriever = rag_chain.HybridRetriever(vectorstore=store, bm25_index=build_bm25_index(chunks), chunks=chunks)
    return Index(store, chunks, retriever, name, shared)


def index_upload(file, name):
    """Parse and index an uploaded PDF held in memory."""
    chunks = ingest.load_and_split_pdf(file)
    name = os.path.basename(name)
    for chunk in chunks:
        chunk.metadata["source"] = name
    store = vectorstore.build_vectorstore(chunks)
    try:
        shared_chat_model(rag_chain.LLM_MODEL)
        return _index(store, chunks, name)
    except Exception:
        vectorstore.drop_vectorstore(store)
        raise


_kb = None
_kb_lock = threading.Lock()


def knowledge_base():
    """Load the shared knowledge base once. None when it has not been seeded."""
    global _kb
    with _kb_lock:
        if _kb is None:
            store = vectorstore.load_knowledge_base()
            if store is None:
                return None
            data = store.get()
            chunks = [Document(page_content=t, metadata=m) for t, m in zip(data["documents"], data["metadatas"])]
            shared_chat_model(rag_chain.LLM_MODEL)
            _kb = _index(store, chunks, "knowledge_base", shared=True)
        return _kb


def reset_knowledge_base():
    global _kb
    with _kb_lock:
        _kb = None


# Sessions


@dataclass
class Session:
    id: str
    index: Index
    mode: str
    last_used: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    closed: bool = False


class SessionStore:
    """In-memory sessions with an idle expiry and a size cap. When full, the
    least recently used idle session is dropped."""

    def __init__(self, max_sessions=None, ttl=None, clock=time.monotonic):
        self.max_sessions = int(max_sessions or env_number("MAX_SESSIONS", 50))
        self.ttl = ttl or env_number("SESSION_TTL_S", 1800.0)
        self.clock = clock
        self._sessions = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self):
        return len(self._sessions)

    def __contains__(self, session_id):
        return self.get(session_id) is not None

    def __getitem__(self, session_id):
        session = self.get(session_id)
        if session is None:
            raise KeyError(session_id)
        return session

    def _expire(self):
        now = self.clock()
        for sid, s in list(self._sessions.items()):
            if now - s.last_used > self.ttl and not s.lock.locked():
                self._drop(sid)

    def _drop(self, session_id):
        session = self._sessions.pop(session_id, None)
        if session is None:
            return False
        session.closed = True
        rag_chain.drop_session(session_id)
        if not session.lock.locked():
            session.index.close()
        return True

    def create(self, index, mode):
        with self._lock:
            self._expire()
            if len(self._sessions) >= self.max_sessions:
                idle = next((sid for sid, s in self._sessions.items() if not s.lock.locked()), None)
                if idle is None:
                    index.close()
                    raise SessionsFull("Too many active sessions. Try again shortly.")
                self._drop(idle)
            session = Session(rag_chain.new_session_id(), index, mode, self.clock())
            self._sessions[session.id] = session
            return session

    def get(self, session_id):
        if not session_id:
            return None
        with self._lock:
            self._expire()
            return self._sessions.get(session_id)

    def delete(self, session_id):
        with self._lock:
            self._expire()
            return self._drop(session_id)

    def clear(self):
        with self._lock:
            for sid in list(self._sessions):
                self._drop(sid)

    @contextmanager
    def use(self, session):
        """Run one request at a time per session."""
        if not session.lock.acquire(blocking=False):
            raise SessionBusy("Another question in this session is still running.")
        try:
            with self._lock:
                if session.closed:
                    raise SessionClosed(session.id)
                session.last_used = self.clock()
                self._sessions.move_to_end(session.id)
            yield session
        finally:
            with self._lock:
                session.last_used = self.clock()
                session.lock.release()
                if session.closed:
                    rag_chain.drop_session(session.id)
                    session.index.close()


sessions = SessionStore()


def clear_history(session_id):
    rag_chain.drop_session(session_id)


# Answering


class _Run:
    def __init__(self, budget, on_stage):
        self.start = time.monotonic()
        self.deadline = self.start + budget
        self.on_stage = on_stage
        self.timings = {}
        self.calls = 0

    def remaining(self):
        return self.deadline - time.monotonic()

    def check(self, stage):
        if self.remaining() <= 0:
            raise PipelineTimeout(f"The request ran out of time before {stage}.")

    @contextmanager
    def stage(self, name):
        if self.on_stage:
            self.on_stage(name)
        began = time.monotonic()
        try:
            yield
        finally:
            self.timings[name] = round((time.monotonic() - began) * 1000, 1)

    def timeout(self):
        return max(0.001, min(call_timeout(), self.remaining()))

    def complete(self, stage, messages):
        self.check(stage)
        with self.stage(stage):
            self.calls += 1
            try:
                reply = shared_chat_model(rag_chain.LLM_MODEL).invoke(messages, timeout=self.timeout())
            except Exception as e:
                if is_timeout(e):
                    raise PipelineTimeout(f"The model took too long during {stage}.") from e
                raise
        return reply.content


def answer(session, question, on_stage=None, setup_ms=None):
    """Answer one question in a session. Raises PipelineTimeout, SessionBusy,
    or SessionClosed when the session was closed."""
    with sessions.use(session):
        return _answer(session, question, _Run(request_timeout(), on_stage), setup_ms)


def _answer(session, question, run, setup_ms):
    index = session.index
    if setup_ms is not None:
        run.timings["setup"] = round(setup_ms, 1)

    with run.stage("gate"):
        score = confidence.score_retrieval_confidence(index.vectorstore, question)

    result = {"confidence": score, "is_fallback": confidence.should_fallback(score), "source_documents": [],
              "verified_sources": [], "unverified_sources": [], "verification_rate": None,
              "claims": [], "unsupported_claims": [], "unchecked_claims": 0, "citation_status": "skipped"}

    if result["is_fallback"]:
        result["answer"] = confidence.build_fallback_response(question, score)["answer"]
    else:
        history = list(rag_chain.store[session.id].messages) if session.id in rag_chain.store else []
        query = question
        if history:
            query = run.complete("rewrite", rag_chain.REWRITE_PROMPT.format_messages(
                input=question, chat_history=history)) or question

        run.check("retrieval")
        with run.stage("retrieval"):
            docs = index.retriever.invoke(query)

        text = run.complete("generation", rag_chain.ANSWER_PROMPT.format_messages(
            input=question, chat_history=history, context="\n\n".join(d.page_content for d in docs)))

        stored = rag_chain.get_session_history(session.id)
        stored.add_user_message(question)
        stored.add_ai_message(text)
        del stored.messages[:-MAX_HISTORY_MESSAGES]

        with run.stage("citations"):
            if run.remaining() <= 0:
                checked = citation_verifier.verify_sources("", docs)
                checked["status"] = "timeout"
            else:
                if docs and text.strip():
                    run.calls += 1
                checked = citation_verifier.verify_sources(text, docs, timeout=run.timeout())
        result.update(answer=text, source_documents=docs, citation_status=checked.pop("status"), **checked)

    run.timings["total"] = round((time.monotonic() - run.start) * 1000 + (setup_ms or 0), 1)
    result.update(timings_ms=run.timings, model_calls=run.calls)
    log.info("answer mode=%s fallback=%s calls=%d citations=%s %s", session.mode, result["is_fallback"],
             run.calls, result["citation_status"], " ".join(f"{k}_ms={v}" for k, v in run.timings.items()))
    return result

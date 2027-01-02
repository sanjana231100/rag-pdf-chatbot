from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import tempfile
import os
import threading
import uuid

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
KB_COLLECTION = "knowledge_base"


def _dir_writable(path):
    return os.path.isdir(path) and os.access(path, os.W_OK)


def resolve_persist_dir(env_var, folder_name):
    """
    Pick a Chroma directory the process can write.

    HF Spaces run as uid 1000. /data is used when persistent storage is
    mounted there. Otherwise $HOME (the image sets this to /home/user).
    /tmp is the last resort: a runtime tmpfs hides files written there
    during docker build.
    """
    override = os.getenv(env_var)
    if override:
        return override
    if _dir_writable("/data"):
        return os.path.join("/data", folder_name)
    home = os.environ.get("HOME")
    if home and _dir_writable(home):
        return os.path.join(home, folder_name)
    return os.path.join(tempfile.gettempdir(), folder_name)


KB_CHROMA_DIR = resolve_persist_dir("KB_CHROMA_DIR", "chroma_kb")


_embedder = None
_embedder_lock = threading.Lock()


def get_embedder():
    """
    Load the HuggingFace embedding model once per process.
    First run downloads ~80MB model to local cache.
    """
    global _embedder
    with _embedder_lock:
        if _embedder is None:
            _embedder = HuggingFaceEmbeddings(
                model_name=EMBEDDING_MODEL,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True}
            )
        return _embedder


def build_vectorstore(chunks):
    """
    Build a private in-memory ChromaDB collection for one upload.
    Every call gets its own collection, so uploads never mix and nothing
    a visitor uploads is written to disk.
    """
    embedder = get_embedder()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedder,
        collection_name=f"upload_{uuid.uuid4().hex}"
    )
    return vectorstore


def drop_vectorstore(vectorstore):
    """Free an upload's collection. The shared knowledge base is left alone."""
    if isinstance(vectorstore, Chroma):
        try:
            vectorstore.delete_collection()
        except Exception:
            pass


class ReadOnlyStore:
    """Read-only view of the shared knowledge base."""

    def __init__(self, store):
        self._store = store

    def similarity_search(self, query, k=4):
        return self._store.similarity_search(query, k=k)

    def similarity_search_with_score(self, query, k=4):
        return self._store.similarity_search_with_score(query, k=k)

    def get(self):
        return self._store.get()


def load_knowledge_base():
    """
    Load a read-only view of the pre-indexed knowledge base collection.
    Returns None if the knowledge base hasn't been seeded yet.
    """
    if not os.path.exists(KB_CHROMA_DIR):
        return None

    try:
        embedder = get_embedder()
        vectorstore = Chroma(
            collection_name=KB_COLLECTION,
            embedding_function=embedder,
            persist_directory=KB_CHROMA_DIR
        )
        count = vectorstore._collection.count()
        if count == 0:
            return None
        return ReadOnlyStore(vectorstore)
    except Exception:
        return None


def search(vectorstore, query, k=4):
    """
    Run a similarity search and return the top-k most relevant chunks.
    """
    return vectorstore.similarity_search(query, k=k)
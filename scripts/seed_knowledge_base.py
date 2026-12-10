"""
Index every PDF in data/knowledge_base/ into the Chroma collection the app loads.

No API key. The Docker image runs this at build time. docker-entrypoint.sh
runs it again at container start and returns immediately when the index is
already there.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from langchain_chroma import Chroma

from src.ingest import load_and_split_pdf
from src.vectorstore import KB_CHROMA_DIR, KB_COLLECTION, get_embedder

KB_DIR = os.path.join(ROOT, "data", "knowledge_base")


def index_is_ready(persist_dir=None):
    path = os.path.join(persist_dir or KB_CHROMA_DIR, "chroma.sqlite3")
    try:
        return os.path.isfile(path) and os.path.getsize(path) > 0
    except OSError:
        return False


def seed():
    persist_dir = KB_CHROMA_DIR
    if index_is_ready(persist_dir):
        print(f"Knowledge base already present at {persist_dir}")
        return True

    print(f"\nLooking for PDFs in: {KB_DIR}")
    print("-" * 50)

    if not os.path.isdir(KB_DIR):
        print(f"Directory not found: {KB_DIR}")
        return False

    pdf_files = sorted(f for f in os.listdir(KB_DIR) if f.lower().endswith(".pdf"))
    if not pdf_files:
        print("No PDF files found in data/knowledge_base/")
        return False

    print(f"Found {len(pdf_files)} PDF(s): {pdf_files}")

    all_chunks = []
    for pdf_file in pdf_files:
        pdf_path = os.path.join(KB_DIR, pdf_file)
        print(f"\nProcessing: {pdf_file}")
        try:
            chunks = load_and_split_pdf(pdf_path)
            print(f"  → {len(chunks)} chunks")
            all_chunks.extend(chunks)
        except Exception as e:
            print(f"  → Error: {e}")
            continue

    if not all_chunks:
        print("\nNo chunks created. Check your PDF files.")
        return False

    print(f"\nTotal chunks: {len(all_chunks)}")
    print(f"Indexing into {persist_dir}")
    print("(First run downloads the embedding model, about 80MB)")
    print("-" * 50)

    os.makedirs(persist_dir, exist_ok=True)
    Chroma.from_documents(
        documents=all_chunks,
        embedding=get_embedder(),
        collection_name=KB_COLLECTION,
        persist_directory=persist_dir,
    )

    if not index_is_ready(persist_dir):
        print(f"Index was not written to {persist_dir}")
        return False

    print("\nKnowledge base indexed successfully.")
    print(f"Collection : {KB_COLLECTION}")
    print(f"Location   : {persist_dir}")
    print(f"Documents  : {len(pdf_files)}")
    print(f"Chunks     : {len(all_chunks)}")
    return True


if __name__ == "__main__":
    sys.exit(0 if seed() else 1)

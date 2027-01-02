"""Question sets and indexes for the end-to-end eval."""

import json
import os
import random
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.hybrid_retriever import assign_chunk_ids, chunk_key

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLDEN_PATH = os.path.join(ROOT, "eval", "golden_qa.json")
HANDBOOK = os.path.join(ROOT, "data", "knowledge_base", "kb_hr_policy.pdf")
SEED = 7
# A chunk counts toward a handbook section when it holds at least this much of it.
MIN_SECTION_CHARS = 100


def load_golden():
    with open(GOLDEN_PATH) as f:
        rows = json.load(f)
    return [{
        "id": str(r["id"]),
        "question": r["question"],
        "reference": r["golden_answer"],
        "category": r["difficulty"],
        "answerable": r["difficulty"] != "no_answer",
        "gold": None if r["difficulty"] == "no_answer" else r["source_section"],
    } for r in rows]


def section_map(chunks, sections):
    """Map chunk key -> handbook sections covered, following headings in reading order."""
    pattern = re.compile("|".join(re.escape(s) for s in sorted(sections)))
    current, out = None, {}
    for chunk in chunks:
        text, pos, covered = chunk.page_content, 0, set()
        for m in pattern.finditer(text):
            if current and m.start() - pos >= MIN_SECTION_CHARS:
                covered.add(current)
            current, pos = m.group(0), m.start()
        if current and (len(text) - pos >= MIN_SECTION_CHARS or not covered):
            covered.add(current)
        out[chunk_key(chunk)] = covered
    return out


def build_golden():
    from src.ingest import load_and_split_pdf
    from src.vectorstore import build_vectorstore

    chunks = load_and_split_pdf(HANDBOOK)
    covered = section_map(chunks, {i["gold"] for i in load_golden() if i["gold"]})
    info = {"corpus": "kb_hr_policy.pdf", "docs": 1, "chunks": len(chunks), "gold_unit": "handbook section"}
    return build_vectorstore(chunks), chunks, covered, info


def load_techqa_sample(n_answerable, n_unanswerable, n_distractors, seed=SEED, cache_dir=None):
    """Seeded sample of questions plus the corpus: gold docs of the sampled
    questions and random other docs."""
    from scripts.download_techqa import CACHE_DIR, download

    cache_dir = cache_dir or CACHE_DIR
    train = os.path.join(cache_dir, "train.json")

    def corpus_files():
        return {n: os.path.join(d, n) for d, _, names in os.walk(cache_dir) for n in names if n.endswith(".txt")}

    files = corpus_files()
    if not os.path.exists(train) or not files:
        download(cache_dir)
        files = corpus_files()
    with open(train, encoding="utf-8") as f:
        rows = sorted(json.load(f), key=lambda r: r["id"])

    rng = random.Random(seed)
    answerable = [r for r in rows if not r["is_impossible"] and r["contexts"] and r["contexts"][0]["filename"] in files]
    impossible = [r for r in rows if r["is_impossible"]]
    picked = rng.sample(answerable, n_answerable) + rng.sample(impossible, n_unanswerable)

    items = [{
        "id": r["id"],
        "question": r["question"].strip(),
        "reference": None if r["is_impossible"] else r["answer"].strip(),
        "category": "unanswerable" if r["is_impossible"] else "answerable",
        "answerable": not r["is_impossible"],
        "gold": None if r["is_impossible"] else r["contexts"][0]["filename"],
    } for r in picked]

    gold = {i["gold"] for i in items if i["gold"]}
    others = rng.sample(sorted(set(files) - gold), n_distractors)
    docs = {}
    for name in sorted(gold) + others:
        with open(files[name], encoding="utf-8", errors="replace") as f:
            docs[name] = f.read().strip()
    return items, docs


def chunk_docs(docs):
    """Same 500/50 split the app uses for PDFs."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50, separators=["\n\n", "\n", ". ", " ", ""]
    )
    pages = [Document(page_content=text, metadata={"source": name, "page": 1}) for name, text in docs.items()]
    return assign_chunk_ids(splitter.split_documents(pages))


def build_techqa(docs):
    from src.vectorstore import build_vectorstore

    chunks = chunk_docs(docs)
    covered = {chunk_key(c): {c.metadata["source"]} for c in chunks}
    info = {"corpus": "TechQA-RAG-Eval subset", "docs": len(docs), "chunks": len(chunks), "gold_unit": "source document"}
    return build_vectorstore(chunks), chunks, covered, info

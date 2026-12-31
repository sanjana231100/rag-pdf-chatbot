"""
Table QA retrieval eval: baseline 500/50 chunking vs table-aware ingestion.

The corpus is three public NIST PDFs (see scripts/download_table_pdfs.py).
Each PDF is chunked both ways and indexed on its own, the same way an uploaded
PDF is indexed in the app. Retrieval is the app default: dense + BM25 fused
with reciprocal rank fusion, reranker off. No Groq key is needed.

A retrieved chunk is relevant when it comes from the gold page and its text
contains the full gold row. Row text is compared after lowercasing and
dropping punctuation and extra whitespace, because the baseline extractor and
pdfplumber do not write cell boundaries the same way. Page numbers are the
physical PDF page, counted from 1.

Metrics per question:
    recall@5            1 if a relevant chunk is in the top 5
    mrr@10              reciprocal rank of the first relevant chunk in the top 10
    citation_hit@1      1 if the top chunk is relevant
    citation_hit@5      1 if any of the top 5 chunks is relevant (same as recall@5)
    gold_row_intact     1 if some chunk from the gold page contains the full gold row,
                        whether or not retrieval found it

Run from the project root:

    python scripts/download_table_pdfs.py
    python eval/table_qa_eval.py
    python eval/table_qa_eval.py --limit 5     # quick smoke run

Writes eval/results/table_qa_<timestamp>.json and .md
"""

import argparse
import json
import os
import random
import re
import statistics
import sys
import tempfile
import unicodedata
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from langchain_chroma import Chroma

from src.hybrid_retriever import build_bm25_index, hybrid_search
from src.ingest import load_and_split_pdf
from src.table_ingest import detect_tables, format_row
from src.vectorstore import get_embedder
from scripts.download_table_pdfs import CACHE_DIR, SOURCES, download

import pdfplumber

RESULTS_DIR = os.path.join(ROOT, "eval", "results")
QA_PATH = os.path.join(ROOT, "eval", "table_qa.json")
CANDIDATES = 20
CONFIGS = ["baseline", "table_aware"]
METRICS = ["recall@5", "mrr@10", "citation_hit@1", "citation_hit@5"]


def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def mrr_at(flags, k):
    for i, hit in enumerate(flags[:k]):
        if hit:
            return 1.0 / (i + 1)
    return 0.0


def paired_bootstrap(a, b, iters=2000, seed=7):
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(b[i] - a[i] for i in idx) / n)
    diffs.sort()
    return diffs[int(0.025 * iters)], diffs[int(0.975 * iters)]


def load_questions(limit=None):
    with open(QA_PATH, encoding="utf-8") as f:
        questions = json.load(f)["questions"]
    if limit:
        questions = questions[:limit]
    return questions


def gold_rows(paths):
    """Map (source, page, table, row) to the gold row text, using the same detector."""
    rows = {}
    for name, path in paths.items():
        with pdfplumber.open(path) as pdf:
            for page_no, page in enumerate(pdf.pages, 1):
                for table_no, table in enumerate(detect_tables(page), 1):
                    for row_no, cells in table["rows"]:
                        rows[(name, page_no, table_no, row_no)] = format_row(cells)
    return rows


def build_indexes(paths, table_aware, embedder, tmp_root):
    indexes = {}
    for name, path in paths.items():
        chunks = load_and_split_pdf(path, table_aware=table_aware)
        persist = os.path.join(tmp_root, ("ta_" if table_aware else "base_") + name)
        store = Chroma.from_documents(
            documents=chunks,
            embedding=embedder,
            collection_name="table_qa",
            persist_directory=persist,
        )
        indexes[name] = {
            "chunks": chunks,
            "store": store,
            "bm25": build_bm25_index(chunks),
        }
    return indexes


def score_question(q, gold_text, index):
    ranked = hybrid_search(index["store"], index["bm25"], index["chunks"], q["question"], top_n=CANDIDATES)
    gold = normalize(gold_text)
    flags = [
        d.metadata.get("page") == q["gold_page"] and gold in normalize(d.page_content)
        for d in ranked
    ]
    intact = any(
        c.metadata.get("page") == q["gold_page"] and gold in normalize(c.page_content)
        for c in index["chunks"]
    )
    top = ranked[0] if ranked else None
    return {
        "recall@5": 1.0 if any(flags[:5]) else 0.0,
        "mrr@10": mrr_at(flags, 10),
        "citation_hit@1": 1.0 if flags[:1] and flags[0] else 0.0,
        "citation_hit@5": 1.0 if any(flags[:5]) else 0.0,
        "gold_row_intact": 1.0 if intact else 0.0,
        "first_relevant_rank": next((i + 1 for i, f in enumerate(flags) if f), None),
        "top_chunk": None if top is None else {
            "page": top.metadata.get("page"),
            "table_index": top.metadata.get("table_index"),
            "row_start": top.metadata.get("row_start"),
            "row_end": top.metadata.get("row_end"),
            "preview": top.page_content[:160],
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N questions")
    args = parser.parse_args()

    paths = download(CACHE_DIR)
    questions = load_questions(args.limit)
    rows = gold_rows(paths)

    gold_texts = []
    for q in questions:
        key = (q["source"], q["gold_page"], q["gold_table"], q["gold_row"])
        if key not in rows:
            raise SystemExit(f"{q['id']}: gold row {key} not found by table detection")
        gold_texts.append(rows[key])

    embedder = get_embedder()
    per_query = {c: {m: [] for m in METRICS + ["gold_row_intact"]} for c in CONFIGS}
    details = []
    chunk_counts = {}

    with tempfile.TemporaryDirectory() as tmp_root:
        indexes = {}
        for c in CONFIGS:
            indexes[c] = build_indexes(paths, c == "table_aware", embedder, tmp_root)
            chunk_counts[c] = {name: len(indexes[c][name]["chunks"]) for name in paths}
            chunk_counts[c]["table_chunks"] = sum(
                1
                for name in paths
                for ch in indexes[c][name]["chunks"]
                if ch.metadata.get("chunk_type") == "table"
            )

        for q, gold_text in zip(questions, gold_texts):
            row = {
                "id": q["id"],
                "question": q["question"],
                "source": q["source"],
                "gold_page": q["gold_page"],
                "gold_table": q["gold_table"],
                "gold_row": q["gold_row"],
                "gold_row_text": gold_text,
            }
            for c in CONFIGS:
                s = score_question(q, gold_text, indexes[c][q["source"]])
                row[c] = s
                for m in METRICS + ["gold_row_intact"]:
                    per_query[c][m].append(s[m])
            details.append(row)

    summary = {}
    for c in CONFIGS:
        summary[c] = {m: round(statistics.mean(per_query[c][m]), 4) for m in METRICS + ["gold_row_intact"]}

    comparisons = {}
    for m in METRICS:
        lo, hi = paired_bootstrap(per_query["baseline"][m], per_query["table_aware"][m])
        comparisons[m] = {
            "delta": round(summary["table_aware"][m] - summary["baseline"][m], 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "significant": lo > 0 or hi < 0,
        }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = {
        "timestamp": datetime.now().isoformat(),
        "dataset": "table QA set over three NIST PDFs",
        "num_questions": len(questions),
        "retrieval": "hybrid (dense + BM25, RRF), reranker off, each PDF indexed separately",
        "candidates": CANDIDATES,
        "sources": {
            name: {"url": info["url"], "sha256": info["sha256"], "title": info["title"]}
            for name, info in SOURCES.items()
        },
        "chunk_counts": chunk_counts,
        "summary": summary,
        "comparisons_table_aware_vs_baseline": comparisons,
        "per_question": details,
    }
    json_path = os.path.join(RESULTS_DIR, f"table_qa_{stamp}.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    lines = [
        f"# Table QA retrieval eval ({len(questions)} questions, {len(paths)} NIST PDFs)",
        "",
        "Hybrid retrieval (dense + BM25, RRF), reranker off. Each PDF is indexed separately.",
        "A chunk is relevant if it is from the gold page and contains the full gold row.",
        "",
        "| Chunking | Recall@5 | MRR@10 | Citation hit@1 | Citation hit@5 | Gold row intact |",
        "|---|---|---|---|---|---|",
    ]
    labels = {"baseline": "Baseline (500/50 chars)", "table_aware": "Table-aware"}
    for c in CONFIGS:
        s = summary[c]
        lines.append(
            f"| {labels[c]} | {s['recall@5']:.3f} | {s['mrr@10']:.3f} | {s['citation_hit@1']:.3f} | "
            f"{s['citation_hit@5']:.3f} | {s['gold_row_intact']:.3f} |"
        )
    lines += ["", "Paired bootstrap, 95% CI on table-aware minus baseline (* = CI excludes zero):", ""]
    for m, v in comparisons.items():
        star = " *" if v["significant"] else ""
        lines.append(f"- {m}: {v['delta']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]{star}")
    lines += ["", "| Question | Gold (page/table/row) | Baseline rank | Table-aware rank |", "|---|---|---|---|"]
    for row in details:
        b = row["baseline"]["first_relevant_rank"] or "-"
        t = row["table_aware"]["first_relevant_rank"] or "-"
        lines.append(
            f"| {row['id']} | {row['gold_page']}/{row['gold_table']}/{row['gold_row']} | {b} | {t} |"
        )
    md_path = os.path.join(RESULTS_DIR, f"table_qa_{stamp}.md")
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\nSaved: {json_path}\n       {md_path}")


if __name__ == "__main__":
    main()

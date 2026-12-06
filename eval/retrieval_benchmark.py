"""
Retrieval ablation on BEIR SciFact using the project's own retrieval code.

Compares five configurations on the same queries:
    dense          ChromaDB + all-MiniLM-L6-v2
    bm25_whitespace  rank-bm25 with the old lowercase + whitespace tokenizer (baseline)
    bm25           rank-bm25 with the project's tokenizer (punctuation-stripped, stemmed)
    hybrid         dense + BM25 fused with reciprocal rank fusion
    dense_rerank   dense candidates reranked by the cross-encoder
    hybrid_rerank  the production pipeline (hybrid top 20, cross-encoder rerank)

Run from the project root (no Groq tokens needed):

    python eval/retrieval_benchmark.py
    python eval/retrieval_benchmark.py --limit 50     # quick smoke run

Writes eval/results/retrieval_benchmark_<timestamp>.json and .md
"""

import argparse
import csv
import gzip
import io
import json
import math
import os
import random
import statistics
import sys
import time
import urllib.request
import zipfile
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

import numpy as np
from langchain_core.documents import Document
from langchain_chroma import Chroma
from rank_bm25 import BM25Okapi

from src.hybrid_retriever import build_bm25_index, bm25_search, reciprocal_rank_fusion
from src.reranker import rerank
from src.vectorstore import get_embedder

CACHE_DIR = os.path.join(ROOT, "eval", ".cache", "scifact")
RESULTS_DIR = os.path.join(ROOT, "eval", "results")
UKP_ZIP_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"

CANDIDATES = 20
CONFIGS = ["dense", "bm25_whitespace", "bm25", "hybrid", "dense_rerank", "hybrid_rerank"]
METRICS = ["recall@5", "mrr@10", "ndcg@10"]


def _read_jsonl(raw: bytes):
    return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]


def _from_hf():
    from huggingface_hub import hf_hub_download

    corpus_path = hf_hub_download("BeIR/scifact", "corpus.jsonl.gz", repo_type="dataset", cache_dir=CACHE_DIR)
    queries_path = hf_hub_download("BeIR/scifact", "queries.jsonl.gz", repo_type="dataset", cache_dir=CACHE_DIR)
    qrels_path = hf_hub_download("BeIR/scifact-qrels", "test.tsv", repo_type="dataset", cache_dir=CACHE_DIR)

    with gzip.open(corpus_path, "rb") as f:
        corpus = _read_jsonl(f.read())
    with gzip.open(queries_path, "rb") as f:
        queries = _read_jsonl(f.read())
    with open(qrels_path, "r", encoding="utf-8") as f:
        qrels_rows = list(csv.reader(f, delimiter="\t"))
    return corpus, queries, qrels_rows


def _from_ukp():
    os.makedirs(CACHE_DIR, exist_ok=True)
    zip_path = os.path.join(CACHE_DIR, "scifact.zip")
    if not os.path.exists(zip_path):
        print(f"Downloading {UKP_ZIP_URL}")
        urllib.request.urlretrieve(UKP_ZIP_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        corpus = _read_jsonl(z.read("scifact/corpus.jsonl"))
        queries = _read_jsonl(z.read("scifact/queries.jsonl"))
        qrels_text = z.read("scifact/qrels/test.tsv").decode("utf-8")
    qrels_rows = list(csv.reader(io.StringIO(qrels_text), delimiter="\t"))
    return corpus, queries, qrels_rows


def load_scifact():
    try:
        corpus, queries, qrels_rows = _from_hf()
        source = "huggingface:BeIR/scifact"
    except Exception as e:
        print(f"HuggingFace download failed ({e}); falling back to UKP mirror")
        corpus, queries, qrels_rows = _from_ukp()
        source = "ukp:scifact.zip"

    qrels = {}
    for row in qrels_rows[1:]:
        if len(row) < 3:
            continue
        qid, doc_id, score = row[0], row[1], int(row[2])
        if score > 0:
            qrels.setdefault(qid, set()).add(doc_id)

    query_text = {q["_id"]: q["text"] for q in queries}
    test_queries = [(qid, query_text[qid]) for qid in sorted(qrels, key=lambda x: int(x)) if qid in query_text]

    docs = [
        Document(
            page_content=(d.get("title", "") + " " + d.get("text", "")).strip(),
            metadata={"doc_id": str(d["_id"])},
        )
        for d in corpus
    ]
    return docs, test_queries, qrels, source


def recall_at(ranked, relevant, k):
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mrr_at(ranked, relevant, k):
    for i, doc_id in enumerate(ranked[:k]):
        if doc_id in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at(ranked, relevant, k):
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def paired_bootstrap(a, b, iters=2000, seed=7):
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(b[i] - a[i] for i in idx) / n)
    diffs.sort()
    return diffs[int(0.025 * iters)], diffs[int(0.975 * iters)]


def ids(docs):
    return [d.metadata["doc_id"] for d in docs]


def build_dense_index(docs, embedder):
    store = Chroma(collection_name=f"scifact_bench_{int(time.time())}", embedding_function=embedder)
    batch = 500
    for i in range(0, len(docs), batch):
        store.add_documents(docs[i:i + batch])
        print(f"  embedded {min(i + batch, len(docs))}/{len(docs)}", end="\r")
    print()
    return store


def whitespace_bm25_search(index, docs, query, k):
    scores = index.get_scores(query.lower().split())
    top = np.argsort(scores)[::-1][:k]
    return [docs[i].metadata["doc_id"] for i in top if scores[i] > 0]


def run_query(query, store, bm25_index, docs, ws_index):
    out, ms = {}, {}

    t0 = time.perf_counter()
    out["bm25_whitespace"] = whitespace_bm25_search(ws_index, docs, query, CANDIDATES)
    ms["bm25_whitespace"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    dense = store.similarity_search(query, k=CANDIDATES)
    t_dense = time.perf_counter() - t0

    t0 = time.perf_counter()
    sparse = bm25_search(bm25_index, docs, query, k=CANDIDATES)
    t_bm25 = time.perf_counter() - t0

    t0 = time.perf_counter()
    fused = reciprocal_rank_fusion(dense, sparse, top_n=CANDIDATES)
    t_fuse = time.perf_counter() - t0

    t0 = time.perf_counter()
    dense_rr = rerank(query, dense, top_k=CANDIDATES)
    t_dense_rr = time.perf_counter() - t0

    t0 = time.perf_counter()
    hybrid_rr = rerank(query, fused, top_k=CANDIDATES)
    t_hybrid_rr = time.perf_counter() - t0

    out["dense"], ms["dense"] = ids(dense), t_dense
    out["bm25"], ms["bm25"] = [d.metadata["doc_id"] for d, _ in sparse], t_bm25
    out["hybrid"], ms["hybrid"] = ids(fused), t_dense + t_bm25 + t_fuse
    out["dense_rerank"], ms["dense_rerank"] = ids(dense_rr), t_dense + t_dense_rr
    out["hybrid_rerank"], ms["hybrid_rerank"] = ids(hybrid_rr), t_dense + t_bm25 + t_fuse + t_hybrid_rr
    return out, {k: v * 1000 for k, v in ms.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N test queries")
    args = parser.parse_args()

    print("Loading BEIR SciFact...")
    docs, queries, qrels, source = load_scifact()
    if args.limit:
        queries = queries[: args.limit]
    print(f"Corpus: {len(docs)} docs | test queries: {len(queries)} | source: {source}")

    print("Building BM25 index...")
    bm25_index = build_bm25_index(docs)
    ws_index = BM25Okapi([d.page_content.lower().split() for d in docs])

    print("Building dense index (first run downloads the embedding model)...")
    embedder = get_embedder()
    store = build_dense_index(docs, embedder)

    print("Warming up cross-encoder...")
    rerank("warm up", docs[:2], top_k=2)

    per_query = {c: {"recall@5": [], "recall@20": [], "mrr@10": [], "ndcg@10": [], "ms": []} for c in CONFIGS}

    for n, (qid, text) in enumerate(queries, 1):
        relevant = qrels[qid]
        ranked, ms = run_query(text, store, bm25_index, docs, ws_index)
        for c in CONFIGS:
            per_query[c]["recall@5"].append(recall_at(ranked[c], relevant, 5))
            per_query[c]["recall@20"].append(recall_at(ranked[c], relevant, 20))
            per_query[c]["mrr@10"].append(mrr_at(ranked[c], relevant, 10))
            per_query[c]["ndcg@10"].append(ndcg_at(ranked[c], relevant, 10))
            per_query[c]["ms"].append(ms[c])
        print(f"  queries {n}/{len(queries)}", end="\r")
    print()

    summary = {}
    for c in CONFIGS:
        m = per_query[c]
        summary[c] = {
            "recall@5": round(statistics.mean(m["recall@5"]), 4),
            "recall@20": round(statistics.mean(m["recall@20"]), 4),
            "mrr@10": round(statistics.mean(m["mrr@10"]), 4),
            "ndcg@10": round(statistics.mean(m["ndcg@10"]), 4),
            "p50_ms": round(statistics.median(m["ms"]), 1),
            "p95_ms": round(sorted(m["ms"])[int(0.95 * (len(m["ms"]) - 1))], 1),
        }

    pairs = [("dense", "hybrid_rerank"), ("dense_rerank", "hybrid_rerank"), ("hybrid", "hybrid_rerank"),
             ("dense", "hybrid"), ("bm25_whitespace", "bm25")]
    comparisons = {}
    for base, target in pairs:
        for metric in METRICS:
            lo, hi = paired_bootstrap(per_query[base][metric], per_query[target][metric])
            comparisons[f"{target}_vs_{base}_{metric}"] = {
                "delta": round(summary[target][metric] - summary[base][metric], 4),
                "ci95": [round(lo, 4), round(hi, 4)],
                "significant": lo > 0 or hi < 0,
            }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = {
        "timestamp": datetime.now().isoformat(),
        "dataset": "BEIR SciFact test",
        "source": source,
        "num_docs": len(docs),
        "num_queries": len(queries),
        "candidates": CANDIDATES,
        "summary": summary,
        "comparisons": comparisons,
    }
    json_path = os.path.join(RESULTS_DIR, f"retrieval_benchmark_{stamp}.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    lines = [
        f"# Retrieval benchmark: BEIR SciFact ({len(queries)} queries, {len(docs)} docs)",
        "",
        "| Config | Recall@5 | Recall@20 | MRR@10 | nDCG@10 | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in CONFIGS:
        s = summary[c]
        lines.append(
            f"| {c} | {s['recall@5']:.3f} | {s['recall@20']:.3f} | {s['mrr@10']:.3f} | "
            f"{s['ndcg@10']:.3f} | {s['p50_ms']:.0f} | {s['p95_ms']:.0f} |"
        )
    lines += ["", "Paired bootstrap, 95% CI on the difference (* = CI excludes zero):", ""]
    for k, v in comparisons.items():
        star = " *" if v["significant"] else ""
        lines.append(f"- {k}: {v['delta']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]{star}")
    md_path = os.path.join(RESULTS_DIR, f"retrieval_benchmark_{stamp}.md")
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\nSaved: {json_path}\n       {md_path}")


if __name__ == "__main__":
    main()

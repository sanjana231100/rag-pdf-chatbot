"""
SciFact check for the whole-identifier BM25 option.

Uses the same 300 test queries and 5,183 documents as eval/retrieval_benchmark.py.
Only hybrid and hybrid with whole IDs are scored, so this file does not replace
the earlier six-config SciFact run.

    python eval/scifact_whole_ids.py
    python eval/scifact_whole_ids.py --limit 20

Writes eval/results/scifact_whole_ids_<timestamp>.json and .md
"""

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from langchain_chroma import Chroma

from src.hybrid_retriever import build_bm25_index, bm25_search, reciprocal_rank_fusion
from src.vectorstore import get_embedder

sys.path.append(os.path.join(ROOT, "eval"))
from retrieval_benchmark import load_scifact

RESULTS_DIR = os.path.join(ROOT, "eval", "results")
CANDIDATES = 20
CONFIGS = ["hybrid", "hybrid_ids"]
METRICS = ["recall@5", "mrr@10", "ndcg@10"]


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
    persist_dir = os.path.join(ROOT, "eval", ".cache", "scifact_chroma")
    os.makedirs(persist_dir, exist_ok=True)
    store = Chroma(
        collection_name="scifact_ids",
        embedding_function=embedder,
        persist_directory=persist_dir,
    )
    try:
        count = store._collection.count()
    except Exception:
        count = 0
    if count == len(docs):
        print(f"Reusing dense index at {persist_dir} ({count} docs)")
        return store
    if count:
        store.delete_collection()
        store = Chroma(
            collection_name="scifact_ids",
            embedding_function=embedder,
            persist_directory=persist_dir,
        )

    batch = 500
    for i in range(0, len(docs), batch):
        store.add_documents(docs[i:i + batch])
        print(f"  embedded {min(i + batch, len(docs))}/{len(docs)}", end="\r")
    print()
    return store


def run_query(query, store, bm25_index, bm25_ids_index, docs):
    t0 = time.perf_counter()
    dense = store.similarity_search(query, k=CANDIDATES)
    t_dense = time.perf_counter() - t0

    t0 = time.perf_counter()
    sparse = bm25_search(bm25_index, docs, query, k=CANDIDATES, keep_whole_ids=False)
    t_bm25 = time.perf_counter() - t0

    t0 = time.perf_counter()
    fused = reciprocal_rank_fusion(dense, sparse, top_n=CANDIDATES)
    t_fuse = time.perf_counter() - t0

    t0 = time.perf_counter()
    sparse_ids = bm25_search(bm25_ids_index, docs, query, k=CANDIDATES, keep_whole_ids=True)
    t_bm25_ids = time.perf_counter() - t0

    t0 = time.perf_counter()
    fused_ids = reciprocal_rank_fusion(dense, sparse_ids, top_n=CANDIDATES)
    t_fuse_ids = time.perf_counter() - t0

    ranked = {"hybrid": ids(fused), "hybrid_ids": ids(fused_ids)}
    ms = {
        "hybrid": (t_dense + t_bm25 + t_fuse) * 1000,
        "hybrid_ids": (t_dense + t_bm25_ids + t_fuse_ids) * 1000,
    }
    return ranked, ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N test queries")
    args = parser.parse_args()

    print("Loading BEIR SciFact...")
    docs, queries, qrels, source = load_scifact()
    if args.limit:
        queries = queries[: args.limit]
    print(f"Corpus: {len(docs)} docs | test queries: {len(queries)} | source: {source}")

    print("Building BM25 indexes...")
    bm25_index = build_bm25_index(docs, keep_whole_ids=False)
    bm25_ids_index = build_bm25_index(docs, keep_whole_ids=True)

    print("Building dense index (first run downloads the embedding model)...")
    store = build_dense_index(docs, get_embedder())

    per_query = {c: {"recall@5": [], "recall@20": [], "mrr@10": [], "ndcg@10": [], "ms": []} for c in CONFIGS}

    for n, (qid, text) in enumerate(queries, 1):
        relevant = qrels[qid]
        ranked, ms = run_query(text, store, bm25_index, bm25_ids_index, docs)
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

    comparisons = {}
    for metric in METRICS:
        lo, hi = paired_bootstrap(per_query["hybrid"][metric], per_query["hybrid_ids"][metric])
        comparisons[f"hybrid_ids_vs_hybrid_{metric}"] = {
            "delta": round(summary["hybrid_ids"][metric] - summary["hybrid"][metric], 4),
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
        "note": "hybrid vs hybrid with whole identifier tokens; earlier six-config SciFact files are unchanged",
        "summary": summary,
        "comparisons": comparisons,
    }
    json_path = os.path.join(RESULTS_DIR, f"scifact_whole_ids_{stamp}.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    lines = [
        f"# SciFact whole-ID check ({len(queries)} queries, {len(docs)} docs)",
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
    md_path = os.path.join(RESULTS_DIR, f"scifact_whole_ids_{stamp}.md")
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\nSaved: {json_path}\n       {md_path}")


if __name__ == "__main__":
    main()

"""
Retrieval ablation on TechQA-RAG-Eval, a technical support set with gold Technotes.

The full corpus is 28,481 documents. Embedding all of them with MiniLM on CPU
takes about two hours, so this script uses a fixed subset:

    - every gold document for the 610 answerable questions (496 unique files)
    - non-gold documents shuffled with random.Random(7) until the corpus has 5,000 files
    - all 610 answerable questions

Unanswerable questions have no gold document and are left out of retrieval scores.

Configs:
    dense          ChromaDB + all-MiniLM-L6-v2
    bm25           rank-bm25 with the project's tokenizer
    hybrid         dense + BM25 fused with reciprocal rank fusion
    hybrid_ids     hybrid with whole identifier tokens kept for BM25
    hybrid_rerank  hybrid top 20, then the cross-encoder

Run from the project root (no Groq tokens needed):

    python scripts/download_techqa.py
    python eval/techqa_benchmark.py
    python eval/techqa_benchmark.py --limit 20     # quick smoke run

Writes eval/results/techqa_benchmark_<timestamp>.json and .md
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

from langchain_core.documents import Document
from langchain_chroma import Chroma

from src.hybrid_retriever import build_bm25_index, bm25_search, reciprocal_rank_fusion
from src.reranker import rerank
from src.vectorstore import get_embedder
from scripts.download_techqa import CACHE_DIR, download

RESULTS_DIR = os.path.join(ROOT, "eval", "results")
CANDIDATES = 20
SUBSET_SIZE = 5000
SUBSET_SEED = 7
CONFIGS = ["dense", "bm25", "hybrid", "hybrid_ids", "hybrid_rerank"]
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


def _corpus_files(cache_dir):
    files = {}
    for dirpath, _, filenames in os.walk(cache_dir):
        for name in filenames:
            if name.endswith(".txt"):
                files[name] = os.path.join(dirpath, name)
    return files


def load_techqa(cache_dir=None, subset_size=SUBSET_SIZE, seed=SUBSET_SEED):
    cache_dir = cache_dir or CACHE_DIR
    train_path = os.path.join(cache_dir, "train.json")
    if not os.path.exists(train_path):
        download(cache_dir)

    with open(train_path, encoding="utf-8") as f:
        rows = json.load(f)

    files = _corpus_files(cache_dir)
    if not files:
        download(cache_dir)
        files = _corpus_files(cache_dir)

    queries = []
    qrels = {}
    gold_ids = set()
    skipped_impossible = 0
    missing_gold = 0
    for row in rows:
        if row.get("is_impossible"):
            skipped_impossible += 1
            continue
        contexts = row.get("contexts") or []
        if not contexts:
            missing_gold += 1
            continue
        doc_id = contexts[0]["filename"]
        if doc_id not in files:
            missing_gold += 1
            continue
        qid = row["id"]
        queries.append((qid, row["question"]))
        qrels[qid] = {doc_id}
        gold_ids.add(doc_id)

    queries.sort(key=lambda item: item[0])

    selected = set(gold_ids)
    others = sorted(name for name in files if name not in gold_ids)
    rng = random.Random(seed)
    rng.shuffle(others)
    target = max(subset_size, len(gold_ids))
    for name in others:
        if len(selected) >= target:
            break
        selected.add(name)

    docs = []
    for name in sorted(selected):
        with open(files[name], encoding="utf-8", errors="replace") as f:
            text = f.read().strip()
        docs.append(Document(page_content=text, metadata={"doc_id": name}))

    meta = {
        "source": "huggingface:nvidia/TechQA-RAG-Eval",
        "license": "Apache-2.0",
        "full_corpus_docs": len(files),
        "subset_size": len(docs),
        "subset_seed": seed,
        "gold_docs": len(gold_ids),
        "answerable_queries": len(queries),
        "skipped_impossible": skipped_impossible,
        "missing_gold": missing_gold,
    }
    return docs, queries, qrels, meta


def build_dense_index(docs, embedder, persist_dir):
    os.makedirs(persist_dir, exist_ok=True)
    store = Chroma(
        collection_name="techqa_bench",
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
            collection_name="techqa_bench",
            embedding_function=embedder,
            persist_directory=persist_dir,
        )

    batch = 250
    for i in range(0, len(docs), batch):
        store.add_documents(docs[i:i + batch])
        print(f"  embedded {min(i + batch, len(docs))}/{len(docs)}", end="\r")
    print()
    return store


def run_query(query, store, bm25_index, bm25_ids_index, docs):
    out, ms = {}, {}

    t0 = time.perf_counter()
    dense = store.similarity_search(query, k=CANDIDATES)
    t_dense = time.perf_counter() - t0

    t0 = time.perf_counter()
    sparse = bm25_search(bm25_index, docs, query, k=CANDIDATES, keep_whole_ids=False)
    t_bm25 = time.perf_counter() - t0

    t0 = time.perf_counter()
    sparse_ids = bm25_search(bm25_ids_index, docs, query, k=CANDIDATES, keep_whole_ids=True)
    t_bm25_ids = time.perf_counter() - t0

    t0 = time.perf_counter()
    fused = reciprocal_rank_fusion(dense, sparse, top_n=CANDIDATES)
    t_fuse = time.perf_counter() - t0

    t0 = time.perf_counter()
    fused_ids = reciprocal_rank_fusion(dense, sparse_ids, top_n=CANDIDATES)
    t_fuse_ids = time.perf_counter() - t0

    t0 = time.perf_counter()
    hybrid_rr = rerank(query, fused, top_k=CANDIDATES)
    t_hybrid_rr = time.perf_counter() - t0

    out["dense"], ms["dense"] = ids(dense), t_dense
    out["bm25"], ms["bm25"] = [d.metadata["doc_id"] for d, _ in sparse], t_bm25
    out["hybrid"], ms["hybrid"] = ids(fused), t_dense + t_bm25 + t_fuse
    out["hybrid_ids"], ms["hybrid_ids"] = ids(fused_ids), t_dense + t_bm25_ids + t_fuse_ids
    out["hybrid_rerank"], ms["hybrid_rerank"] = ids(hybrid_rr), t_dense + t_bm25 + t_fuse + t_hybrid_rr
    return out, {k: v * 1000 for k, v in ms.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N answerable queries")
    parser.add_argument("--subset-size", type=int, default=SUBSET_SIZE)
    args = parser.parse_args()

    print("Loading TechQA-RAG-Eval...")
    docs, queries, qrels, meta = load_techqa(subset_size=args.subset_size)
    if args.limit:
        queries = queries[: args.limit]
    print(
        f"Corpus subset: {len(docs)} docs (full {meta['full_corpus_docs']}) | "
        f"queries: {len(queries)} | gold docs: {meta['gold_docs']} | seed: {meta['subset_seed']}"
    )

    print("Building BM25 indexes...")
    bm25_index = build_bm25_index(docs, keep_whole_ids=False)
    bm25_ids_index = build_bm25_index(docs, keep_whole_ids=True)

    print("Building dense index (first run downloads the embedding model)...")
    embedder = get_embedder()
    persist_dir = os.path.join(CACHE_DIR, f"chroma_{len(docs)}_seed{meta['subset_seed']}")
    store = build_dense_index(docs, embedder, persist_dir)

    print("Warming up cross-encoder...")
    rerank("warm up", docs[:2], top_k=2)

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

    pairs = [
        ("dense", "hybrid"),
        ("bm25", "hybrid"),
        ("hybrid", "hybrid_ids"),
        ("hybrid", "hybrid_rerank"),
        ("dense", "hybrid_rerank"),
    ]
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
        "dataset": "TechQA-RAG-Eval answerable subset",
        "source": meta["source"],
        "license": meta["license"],
        "num_docs": len(docs),
        "num_queries": len(queries),
        "candidates": CANDIDATES,
        "subset": meta,
        "summary": summary,
        "comparisons": comparisons,
    }
    json_path = os.path.join(RESULTS_DIR, f"techqa_benchmark_{stamp}.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    lines = [
        f"# Retrieval benchmark: TechQA-RAG-Eval ({len(queries)} queries, {len(docs)} docs)",
        "",
        f"Fixed subset of the {meta['full_corpus_docs']}-document corpus: all {meta['gold_docs']} gold documents "
        f"plus distractors shuffled with seed {meta['subset_seed']}. License: {meta['license']}.",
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
    md_path = os.path.join(RESULTS_DIR, f"techqa_benchmark_{stamp}.md")
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\nSaved: {json_path}\n       {md_path}")


if __name__ == "__main__":
    main()

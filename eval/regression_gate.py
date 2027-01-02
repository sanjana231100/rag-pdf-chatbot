"""
Cheap retrieval regression check for CI. No generation model is used.

Scores BM25 and hybrid retrieval on a fixed SciFact subset (150 test queries,
their gold documents and 600 distractors) and compares each query with the
stored baseline in eval/gate_baseline.json.

A metric fails when the mean drops by more than MAX_DROP and the paired 95%
bootstrap interval lies entirely below zero, so small numeric noise passes.

    python eval/regression_gate.py
    python eval/regression_gate.py --update     # rewrite the baseline
"""

import argparse
import json
import os
import random
import sys
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from eval.metrics import ndcg_at, paired_bootstrap, recall_at
from src.hybrid_retriever import bm25_search, build_bm25_index, reciprocal_rank_fusion

BASELINE_PATH = os.path.join(ROOT, "eval", "gate_baseline.json")
N_QUERIES = 150
N_DISTRACTORS = 600
MAX_DROP = 0.02
SEED = 7


def subset(docs, queries, qrels):
    rng = random.Random(SEED)
    queries = sorted(rng.sample(queries, N_QUERIES))
    gold = set().union(*(qrels[q] for q, _ in queries))
    by_id = {d.metadata["doc_id"]: d for d in docs}
    others = rng.sample(sorted(set(by_id) - gold), N_DISTRACTORS)
    return [by_id[i] for i in sorted(gold & set(by_id)) + others], queries


def score(docs, queries, qrels, store):
    index = build_bm25_index(docs)
    out = {}
    for qid, text in queries:
        dense = store.similarity_search(text, k=20)
        sparse = bm25_search(index, docs, text, k=20)
        runs = {"bm25": [d for d, _ in sparse], "hybrid": reciprocal_rank_fusion(dense, sparse, top_n=20)}
        row = {}
        for name, ranked in runs.items():
            ids = [d.metadata["doc_id"] for d in ranked]
            row[f"{name}_ndcg@10"] = round(ndcg_at(ids, qrels[qid], 10), 4)
            row[f"{name}_recall@5"] = round(recall_at(ids, qrels[qid], 5), 4)
        out[qid] = row
    return out


def compare(baseline, current, max_drop=MAX_DROP):
    if set(baseline) != set(current):
        raise ValueError("Query set differs from the baseline. Rerun with --update.")
    qids = sorted(baseline)
    results = {}
    for metric in sorted(baseline[qids[0]]):
        a = [baseline[q][metric] for q in qids]
        b = [current[q][metric] for q in qids]
        delta = (sum(b) - sum(a)) / len(qids)
        lo, hi = paired_bootstrap(a, b)
        results[metric] = {
            "baseline": sum(a) / len(qids), "current": sum(b) / len(qids), "delta": delta,
            "ci95": (lo, hi), "failed": delta < -max_drop and hi < 0,
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--update", action="store_true", help="store this run as the baseline")
    args = parser.parse_args()

    from langchain_chroma import Chroma
    from eval.retrieval_benchmark import load_scifact
    from src.vectorstore import get_embedder

    docs, queries, qrels, _ = load_scifact()
    docs, queries = subset(docs, queries, qrels)
    store = Chroma.from_documents(docs, embedding=get_embedder(), collection_name=f"gate_{uuid.uuid4().hex}")
    current = score(docs, queries, qrels, store)

    if args.update:
        with open(BASELINE_PATH, "w") as f:
            json.dump(current, f, indent=1, sort_keys=True)
            f.write("\n")
        print(f"Wrote {BASELINE_PATH}")
        return 0

    with open(BASELINE_PATH) as f:
        results = compare(json.load(f), current)
    for metric, r in results.items():
        status = "FAIL" if r["failed"] else "ok"
        print(f"{status:4} {metric}: {r['baseline']:.3f} -> {r['current']:.3f} "
              f"({r['delta']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}])")
    return 1 if any(r["failed"] for r in results.values()) else 0


if __name__ == "__main__":
    sys.exit(main())

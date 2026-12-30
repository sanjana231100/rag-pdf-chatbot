# SciFact whole-ID check (300 queries, 5183 docs)

| Config | Recall@5 | Recall@20 | MRR@10 | nDCG@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| hybrid | 0.748 | 0.883 | 0.665 | 0.701 | 54 | 96 |
| hybrid_ids | 0.753 | 0.890 | 0.666 | 0.703 | 54 | 97 |

Paired bootstrap, 95% CI on the difference (* = CI excludes zero):

- hybrid_ids_vs_hybrid_recall@5: +0.006 [-0.002, +0.017]
- hybrid_ids_vs_hybrid_mrr@10: +0.002 [-0.008, +0.010]
- hybrid_ids_vs_hybrid_ndcg@10: +0.002 [-0.006, +0.010]

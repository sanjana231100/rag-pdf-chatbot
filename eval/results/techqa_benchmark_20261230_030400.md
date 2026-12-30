# Retrieval benchmark: TechQA-RAG-Eval (610 queries, 5000 docs)

Fixed subset of the 28481-document corpus: all 496 gold documents plus distractors shuffled with seed 7. License: Apache-2.0.

| Config | Recall@5 | Recall@20 | MRR@10 | nDCG@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| dense | 0.734 | 0.831 | 0.613 | 0.652 | 39 | 1110 |
| bm25 | 0.728 | 0.836 | 0.633 | 0.668 | 176 | 488 |
| hybrid | 0.752 | 0.869 | 0.590 | 0.648 | 236 | 1484 |
| hybrid_ids | 0.751 | 0.875 | 0.590 | 0.650 | 244 | 1442 |
| hybrid_rerank | 0.734 | 0.869 | 0.630 | 0.674 | 1612 | 7142 |

Paired bootstrap, 95% CI on the difference (* = CI excludes zero):

- hybrid_vs_dense_recall@5: +0.018 [-0.008, +0.044]
- hybrid_vs_dense_mrr@10: -0.023 [-0.047, +0.001]
- hybrid_vs_dense_ndcg@10: -0.004 [-0.026, +0.018]
- hybrid_vs_bm25_recall@5: +0.025 [-0.011, +0.061]
- hybrid_vs_bm25_mrr@10: -0.043 [-0.075, -0.011] *
- hybrid_vs_bm25_ndcg@10: -0.020 [-0.048, +0.008]
- hybrid_ids_vs_hybrid_recall@5: -0.002 [-0.010, +0.007]
- hybrid_ids_vs_hybrid_mrr@10: +0.000 [-0.007, +0.007]
- hybrid_ids_vs_hybrid_ndcg@10: +0.002 [-0.004, +0.008]
- hybrid_rerank_vs_hybrid_recall@5: -0.018 [-0.048, +0.008]
- hybrid_rerank_vs_hybrid_mrr@10: +0.040 [+0.012, +0.068] *
- hybrid_rerank_vs_hybrid_ndcg@10: +0.026 [+0.004, +0.049] *
- hybrid_rerank_vs_dense_recall@5: +0.000 [-0.034, +0.033]
- hybrid_rerank_vs_dense_mrr@10: +0.017 [-0.012, +0.048]
- hybrid_rerank_vs_dense_ndcg@10: +0.022 [-0.004, +0.049]

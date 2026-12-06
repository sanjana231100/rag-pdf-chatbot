# Retrieval benchmark: BEIR SciFact (300 queries, 5183 docs)

| Config | Recall@5 | Recall@20 | MRR@10 | nDCG@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| dense | 0.735 | 0.834 | 0.601 | 0.642 | 7 | 9 |
| bm25_whitespace | 0.616 | 0.737 | 0.524 | 0.560 | 10 | 16 |
| bm25 | 0.744 | 0.856 | 0.643 | 0.678 | 8 | 15 |
| hybrid | 0.748 | 0.883 | 0.665 | 0.701 | 15 | 22 |
| dense_rerank | 0.740 | 0.834 | 0.651 | 0.682 | 295 | 322 |
| hybrid_rerank | 0.749 | 0.883 | 0.667 | 0.702 | 303 | 340 |

Paired bootstrap, 95% CI on the difference (* = CI excludes zero):

- hybrid_rerank_vs_dense_recall@5: +0.014 [-0.027, +0.054]
- hybrid_rerank_vs_dense_mrr@10: +0.066 [+0.030, +0.104] *
- hybrid_rerank_vs_dense_ndcg@10: +0.060 [+0.030, +0.092] *
- hybrid_rerank_vs_dense_rerank_recall@5: +0.009 [-0.019, +0.036]
- hybrid_rerank_vs_dense_rerank_mrr@10: +0.016 [-0.001, +0.035]
- hybrid_rerank_vs_dense_rerank_ndcg@10: +0.019 [+0.001, +0.040] *
- hybrid_rerank_vs_hybrid_recall@5: +0.001 [-0.035, +0.038]
- hybrid_rerank_vs_hybrid_mrr@10: +0.002 [-0.029, +0.034]
- hybrid_rerank_vs_hybrid_ndcg@10: +0.000 [-0.025, +0.026]
- hybrid_vs_dense_recall@5: +0.013 [-0.018, +0.044]
- hybrid_vs_dense_mrr@10: +0.064 [+0.041, +0.089] *
- hybrid_vs_dense_ndcg@10: +0.059 [+0.039, +0.082] *
- bm25_vs_bm25_whitespace_recall@5: +0.129 [+0.088, +0.171] *
- bm25_vs_bm25_whitespace_mrr@10: +0.118 [+0.088, +0.152] *
- bm25_vs_bm25_whitespace_ndcg@10: +0.118 [+0.090, +0.151] *

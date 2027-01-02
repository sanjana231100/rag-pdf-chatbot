# End-to-end eval: techqa with Qwen2.5-1.5B-Instruct (Q4_K_M)

Generator: **Qwen2.5-1.5B-Instruct (Q4_K_M)** (local backend). These numbers describe this model only.

- Command: `python eval/run_eval.py --backend local --dataset techqa`
- Scores recomputed from the saved answers with `python eval/run_eval.py --rescore eval/results/e2e/local_qwen2.5-1.5b-instruct-q4-k-m/techqa_20270102_025524`
- Items done: 80/80
- Questions: 30 answerable, 20 unanswerable
- Corpus: TechQA-RAG-Eval subset, 300 docs, 3142 chunks. Gold source unit: source document.
- Correctness scorer: nli_recall_mix >= 0.225 (cross-encoder/nli-deberta-v3-small). Grounding scorer: minicheck_min >= 0.068 (lytang/MiniCheck-RoBERTa-Large).
- Citations: best chunk per claim with support >= 0.50 (lytang/MiniCheck-RoBERTa-Large).
- Gate threshold 0.13. Hardware: Intel(R) Xeon(R) Processor, 4 logical CPUs.
- Model calls: 80 (52707 input and 3981 output tokens, 0 retries, 0 s spent pacing or retrying).

Brackets are 95% intervals.

| Metric | hybrid | oracle |
|---|---|---|
| Correct (answerable questions) | 0.200 (6/30) [0.10, 0.37] | 0.333 (10/30) [0.19, 0.51] |
| Token F1 | 0.145 (n=30) [0.07, 0.24] | 0.252 (n=30) [0.16, 0.35] |
| Token recall | 0.175 (n=30) [0.08, 0.29] | 0.265 (n=30) [0.16, 0.38] |
| Grounded (answered questions) | 0.346 (9/26) [0.19, 0.54] | 0.429 (9/21) [0.24, 0.63] |
| Citation hit (a cited chunk is from the gold source) | 0.412 (7/17) [0.22, 0.64] | n/a |
| Citation precision | 0.692 (9/13) [0.36, 1.00] | n/a |
| No chunk cited | 0.471 (8/17) [0.26, 0.69] | n/a |
| Gold source in retrieved context | 0.900 (27/30) [0.74, 0.97] | 1.000 (30/30) [0.89, 1.00] |
| Refusal recall | 0.550 (11/20) [0.34, 0.74] | n/a |
| Refusal precision | 0.458 (11/24) [0.28, 0.65] | n/a |
| False refusals | 0.433 (13/30) [0.27, 0.61] | 0.300 (9/30) [0.17, 0.48] |
| Gate only: refusal recall | 0.000 (0/20) [0.00, 0.16] | n/a |
| Gate only: false refusals | 0.000 (0/30) [0.00, 0.11] | n/a |
| Answers cut at the token limit | 0.060 (3/50) [0.02, 0.16] | 0.000 (0/30) [0.00, 0.11] |
| Latency p50 | 6.55 s | 5.77 s |
| Latency p95 | 17.06 s | 9.50 s |

Latency covers the gate, retrieval and generation. It excludes questions stopped by the gate, scoring, and rate limit waits. Oracle latency is generation only.

Paired differences on answerable questions:

- oracle_vs_hybrid correct: +0.133 [+0.033, +0.267] (n=30)
- oracle_vs_hybrid token_f1: +0.107 [+0.054, +0.182] (n=30)

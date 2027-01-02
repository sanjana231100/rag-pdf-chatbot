# End-to-end eval: techqa with openai/gpt-oss-120b

Generator: **openai/gpt-oss-120b** (groq backend). These numbers describe this model only.

- Command: `python eval/run_eval.py --backend groq --dataset techqa`
- Items done: 51/80 (incomplete run)
- Questions: 30 answerable, 20 unanswerable
- Corpus: TechQA-RAG-Eval subset, 300 docs, 3142 chunks. Gold source unit: source document.
- Correctness scorer: nli_recall_mix >= 0.225 (cross-encoder/nli-deberta-v3-small). Grounding scorer: minicheck_min >= 0.068 (lytang/MiniCheck-RoBERTa-Large).
- Citations: best chunk per claim with support >= 0.50 (lytang/MiniCheck-RoBERTa-Large).
- Gate threshold 0.13. Hardware: Intel(R) Xeon(R) Processor, 8 logical CPUs.
- Model calls: 51 (34452 input and 13969 output tokens, 2 retries, 246 s spent pacing or retrying).

Brackets are 95% intervals.

| Metric | hybrid | oracle |
|---|---|---|
| Correct (answerable questions) | 0.308 (8/26) [0.17, 0.50] | 0.360 (9/25) [0.20, 0.55] |
| Token F1 | 0.139 (n=26) [0.07, 0.21] | 0.205 (n=25) [0.12, 0.30] |
| Token recall | 0.201 (n=26) [0.11, 0.30] | 0.317 (n=25) [0.20, 0.44] |
| Grounded (answered questions) | 0.571 (8/14) [0.33, 0.79] | 0.250 (4/16) [0.10, 0.49] |
| Citation hit (a cited chunk is from the gold source) | 0.643 (9/14) [0.39, 0.84] | n/a |
| Citation precision | 0.636 (14/22) [0.36, 0.86] | n/a |
| No chunk cited | 0.143 (2/14) [0.04, 0.40] | n/a |
| Gold source in retrieved context | 0.885 (23/26) [0.71, 0.96] | 1.000 (25/25) [0.87, 1.00] |
| False refusals | 0.462 (12/26) [0.29, 0.65] | 0.360 (9/25) [0.20, 0.55] |
| Answers cut at the token limit | 0.000 (0/26) [0.00, 0.13] | 0.000 (0/25) [0.00, 0.13] |
| Latency p50 | 0.66 s | 0.55 s |
| Latency p95 | 0.95 s | 0.88 s |

Latency covers the gate, retrieval and generation. It excludes questions stopped by the gate, scoring, and rate limit waits. Oracle latency is generation only.

Paired differences on answerable questions:

- oracle_vs_hybrid correct: +0.040 [-0.200, +0.320] (n=25)
- oracle_vs_hybrid token_f1: +0.061 [-0.023, +0.167] (n=25)

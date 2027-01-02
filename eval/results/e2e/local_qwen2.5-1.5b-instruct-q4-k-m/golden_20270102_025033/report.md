# End-to-end eval: golden with Qwen2.5-1.5B-Instruct (Q4_K_M)

Generator: **Qwen2.5-1.5B-Instruct (Q4_K_M)** (local backend). These numbers describe this model only.

- Command: `python eval/run_eval.py --backend local --dataset golden`
- Scores recomputed from the saved answers with `python eval/run_eval.py --rescore eval/results/e2e/local_qwen2.5-1.5b-instruct-q4-k-m/golden_20270102_025033`
- Items done: 50/50
- Questions: 43 answerable, 7 unanswerable
- Corpus: kb_hr_policy.pdf, 1 docs, 7 chunks. Gold source unit: handbook section.
- Correctness scorer: nli_recall_mix >= 0.225 (cross-encoder/nli-deberta-v3-small). Grounding scorer: minicheck_min >= 0.068 (lytang/MiniCheck-RoBERTa-Large).
- Citations: best chunk per claim with support >= 0.50 (lytang/MiniCheck-RoBERTa-Large).
- Gate threshold 0.13. Hardware: Intel(R) Xeon(R) Processor, 4 logical CPUs.
- Model calls: 49 (25715 input and 922 output tokens, 0 retries, 0 s spent pacing or retrying).

Brackets are 95% intervals.

| Metric | hybrid |
|---|---|
| Correct (answerable questions) | 0.814 (35/43) [0.67, 0.90] |
| Token F1 | 0.554 (n=43) [0.47, 0.63] |
| Token recall | 0.752 (n=43) [0.66, 0.83] |
| Grounded (answered questions) | 0.861 (37/43) [0.73, 0.93] |
| Citation hit (a cited chunk is from the gold source) | 0.833 (35/42) [0.69, 0.92] |
| Citation precision | 0.972 (35/36) [0.92, 1.00] |
| No chunk cited | 0.167 (7/42) [0.08, 0.31] |
| Gold source in retrieved context | 1.000 (43/43) [0.92, 1.00] |
| Refusal recall | 0.857 (6/7) [0.49, 0.97] |
| Refusal precision | 0.857 (6/7) [0.49, 0.97] |
| False refusals | 0.023 (1/43) [0.00, 0.12] |
| Gate only: refusal recall | 0.143 (1/7) [0.03, 0.51] |
| Gate only: false refusals | 0.000 (0/43) [0.00, 0.08] |
| Answers cut at the token limit | 0.000 (0/49) [0.00, 0.07] |
| Latency p50 | 4.67 s |
| Latency p95 | 6.28 s |

Latency covers the gate, retrieval and generation. It excludes questions stopped by the gate, scoring, and rate limit waits. Oracle latency is generation only.

| Category (hybrid) | n | Correct | Refused |
|---|---|---|---|
| straightforward | 25 | 23/25 | 0/25 |
| multi_hop | 10 | 6/10 | 0/10 |
| no_answer | 7 | n/a | 6/7 |
| ambiguous | 5 | 3/5 | 1/5 |
| misconception | 3 | 3/3 | 0/3 |

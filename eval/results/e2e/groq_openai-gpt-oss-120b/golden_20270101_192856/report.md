# End-to-end eval: golden with openai/gpt-oss-120b

Generator: **openai/gpt-oss-120b** (groq backend). These numbers describe this model only.

- Command: `python eval/run_eval.py --backend groq --dataset golden`
- Items done: 50/50
- Questions: 43 answerable, 7 unanswerable
- Corpus: kb_hr_policy.pdf, 1 docs, 7 chunks. Gold source unit: handbook section.
- Correctness scorer: nli_recall_mix >= 0.225 (cross-encoder/nli-deberta-v3-small). Grounding scorer: minicheck_min >= 0.068 (lytang/MiniCheck-RoBERTa-Large).
- Citations: best chunk per claim with support >= 0.50 (lytang/MiniCheck-RoBERTa-Large).
- Gate threshold 0.13. Hardware: Intel(R) Xeon(R) Processor, 8 logical CPUs.
- Model calls: 49 (28494 input and 4891 output tokens, 24 retries, 270 s spent pacing or retrying).

Brackets are 95% intervals.

| Metric | hybrid |
|---|---|
| Correct (answerable questions) | 0.930 (40/43) [0.81, 0.98] |
| Token F1 | 0.543 (n=43) [0.48, 0.61] |
| Token recall | 0.825 (n=43) [0.76, 0.89] |
| Grounded (answered questions) | 0.833 (35/42) [0.69, 0.92] |
| Citation hit (a cited chunk is from the gold source) | 0.786 (33/42) [0.64, 0.88] |
| Citation precision | 0.973 (36/37) [0.92, 1.00] |
| No chunk cited | 0.214 (9/42) [0.12, 0.36] |
| Gold source in retrieved context | 1.000 (43/43) [0.92, 1.00] |
| Refusal recall | 1.000 (7/7) [0.65, 1.00] |
| Refusal precision | 0.875 (7/8) [0.53, 0.98] |
| False refusals | 0.023 (1/43) [0.00, 0.12] |
| Gate only: refusal recall | 0.143 (1/7) [0.03, 0.51] |
| Gate only: false refusals | 0.000 (0/43) [0.00, 0.08] |
| Answers cut at the token limit | 0.000 (0/49) [0.00, 0.07] |
| Latency p50 | 0.41 s |
| Latency p95 | 0.58 s |

Latency covers the gate, retrieval and generation. It excludes questions stopped by the gate, scoring, and rate limit waits. Oracle latency is generation only.

| Category (hybrid) | n | Correct | Refused |
|---|---|---|---|
| straightforward | 25 | 24/25 | 0/25 |
| multi_hop | 10 | 8/10 | 1/10 |
| no_answer | 7 | n/a | 7/7 |
| ambiguous | 5 | 5/5 | 0/5 |
| misconception | 3 | 3/3 | 0/3 |

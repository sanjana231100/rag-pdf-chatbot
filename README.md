---
title: RAG PDF Chatbot
emoji: 📄
colorFrom: blue
colorTo: purple
sdk: docker
app_file: app.py
pinned: false
---

# RAG PDF Chatbot

[![CI](https://github.com/sanjana231100/rag-pdf-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/sanjana231100/rag-pdf-chatbot/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Hybrid retrieval over PDFs. Dense search and BM25 run on the same chunks, reciprocal rank fusion merges them, an optional cross-encoder can rescore the list, low-confidence questions skip the LLM, and a citation check marks which chunks support the answer.

On BEIR SciFact (300 queries, 5,183 documents), hybrid retrieval beats dense-only by 0.059 nDCG@10 (0.642 to 0.701). Fixing the BM25 tokenizer (stemming and stripping punctuation) raised BM25 nDCG@10 from 0.560 to 0.678. Adding the cross-encoder reranker on top of hybrid changed nDCG@10 by +0.000 (interval [-0.025, +0.026]) while p50 latency went from 15 ms to 303 ms.

A second retrieval run on TechQA-RAG-Eval (610 answerable queries, 5,000-document subset) did not show the same hybrid gain. Hybrid nDCG@10 was 0.648 versus 0.652 for dense-only, interval [-0.026, +0.018]. Keeping whole identifier tokens changed hybrid nDCG@10 by +0.002 on TechQA and +0.002 on SciFact. Both intervals include zero, so that tokenizer option stays off.

Each upload now gets its own in-memory index and a random session ID, citation checks fail closed, and fusion matches chunks by a stable ID. With that ID, table-aware MRR@10 on the table QA set went from 0.739 to 0.757 ([`table_qa_20270102_020533`](eval/results/table_qa_20270102_020533.md)). See [Sessions and correctness](#sessions-and-correctness).

With a small local model, Qwen2.5-1.5B-Instruct (Q4_K_M), the pipeline answered 35/43 handbook questions correctly and 6/30 on a TechQA sample. With `openai/gpt-oss-120b` on Groq, it answered 40/43 handbook questions correctly. See [End-to-end answers](#end-to-end-answers) for the commands and intervals.

The app and API share one pipeline that checks citations in a single model call. On 10 handbook questions with the local model, calls per answer fell from 6 to 2 while latency stayed about the same. See [Request path and performance](#request-path-and-performance).

## Live demo

[huggingface.co/spaces/sanjana231100/rag-pdf-chatbot](https://huggingface.co/spaces/sanjana231100/rag-pdf-chatbot)

The Space builds the Dockerfile and runs `streamlit run app.py` on port 7860. Knowledge base mode uses the sample handbook shipped in the repo. FastAPI is the local API.

## Results

Six configs. The table is the rounded summary in [`eval/results/retrieval_benchmark_20261205_180035.md`](eval/results/retrieval_benchmark_20261205_180035.md). Unrounded scores are in the matching `.json`.

| Config | Recall@5 | Recall@20 | MRR@10 | nDCG@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| Dense only | 0.735 | 0.834 | 0.601 | 0.642 | 7 | 9 |
| BM25, whitespace tokenizer | 0.616 | 0.737 | 0.524 | 0.560 | 10 | 16 |
| BM25, stemmed tokenizer | 0.744 | 0.856 | 0.643 | 0.678 | 8 | 15 |
| Hybrid (RRF) | 0.748 | 0.883 | 0.665 | 0.701 | 15 | 22 |
| Dense + rerank | 0.740 | 0.834 | 0.651 | 0.682 | 295 | 322 |
| Hybrid + rerank | 0.749 | 0.883 | 0.667 | 0.702 | 303 | 340 |

Paired bootstrap, 95% CI, from that same file:

- Stemming and stripping punctuation raised BM25 over the whitespace tokenizer by 0.118 nDCG@10 [+0.090, +0.151] and 0.129 Recall@5 [+0.088, +0.171]. Both intervals exclude zero.
- Hybrid retrieval beats dense-only by 0.059 nDCG@10 [+0.039, +0.082] and 0.064 MRR@10 [+0.041, +0.089]. Both intervals exclude zero. Hybrid vs dense Recall@5 is +0.013 [-0.018, +0.044]. That interval includes zero.
- Adding the cross-encoder on top of hybrid changed nDCG@10 by +0.000 [-0.025, +0.026]. p50 latency went from 15 ms (hybrid) to 303 ms (hybrid + rerank).

## Quickstart

```bash
git clone https://github.com/sanjana231100/rag-pdf-chatbot.git
cd rag-pdf-chatbot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Put `GROQ_API_KEY` in `.env`. Get a key at https://console.groq.com. The default model is `openai/gpt-oss-120b` (`LLM_MODEL` overrides it).

The sample file is `data/knowledge_base/kb_hr_policy.pdf`, a fictional TechCorp handbook. Indexing it does not need a Groq key:

```bash
python scripts/seed_knowledge_base.py
streamlit run app.py
```

The index is written to `/data/chroma_kb` when `/data` is writable, otherwise to `$HOME/chroma_kb` (`/home/user` in the image, which runs as uid 1000). The script does nothing when `chroma.sqlite3` is already there. The Docker image runs it at build time, and `docker-entrypoint.sh` runs it again at start only when the index is missing.

Local API, optional:

```bash
uvicorn api.main:app --reload --port 8001
```

OpenAPI is at http://localhost:8001/docs.

| Method | Path | What it does |
|---|---|---|
| POST | `/v1/ingest` | Index an uploaded PDF |
| POST | `/v1/ask` | Ask a question |
| GET | `/v1/documents?session_id=...` | Show the document for one session |
| DELETE | `/v1/sessions/{session_id}` | End a session |
| GET | `/v1/health` | Health check |
| GET | `/docs` | OpenAPI docs |

Send the `session_id` from `/v1/ingest` with each `/v1/ask` call. For the handbook, send `"mode": "kb"` without a `session_id` to start a conversation, then reuse the one returned.

```bash
docker compose up
```

Compose starts the API on port 8001 and Streamlit on port 7860.

```bash
pytest
```

The suite mocks Groq and the reranker, and it does not download models. `tests/test_regressions.py` covers session isolation, citation checks and fusion IDs.

## Architecture

```mermaid
flowchart TD
  q[Question] --> gate{"Dense confidence below 0.13"}
  gate -->|yes| fallback[Fallback response]
  gate -->|no| hybrid["Hybrid retrieval<br/>dense + BM25, RRF, top 20"]
  hybrid --> top5["Top 5 hybrid chunks"]
  hybrid -.->|USE_RERANKER=true| rerank["Cross-encoder<br/>top 5"]
  top5 --> llm["openai/gpt-oss-120b"]
  rerank --> llm
  llm --> cite[Citation check]
  cite --> out[Answer and sources]
```

PDFs are split into chunks of 500 characters with 50 overlap. Dense search uses `sentence-transformers/all-MiniLM-L6-v2`. BM25 tokens are lowercased, stripped of punctuation, and stemmed, so "Cells," and "cell" both become "cell". An optional flag can also keep a whole identifier such as `etch-07`. Reciprocal rank fusion uses k = 60 and keeps 20 candidates. By default the top 5 fused chunks go to the LLM. Set `USE_RERANKER=true` to load `cross-encoder/ms-marco-MiniLM-L-6-v2` and rescore those pairs.

Below 0.13, `src/confidence.py` returns a fallback and does not call the LLM. Otherwise the LLM answers from the retrieved chunks. The citation check sends up to 10 claims from the answer and all retrieved chunks to an LLM-as-judge in one call. Verified and unverified chunks are listed separately, along with claims no chunk supports.

Upload a PDF, or query the handbook already in the index.

| Piece | Role |
|---|---|
| all-MiniLM-L6-v2 | Dense embeddings, local |
| rank-bm25 | Keyword search |
| ChromaDB | Vector store |
| ms-marco-MiniLM-L-6-v2 | Optional cross-encoder reranker, off unless `USE_RERANKER=true` |
| openai/gpt-oss-120b on Groq | Generator and citation judge |
| LangChain | Retrieval chain |
| FastAPI | Local HTTP API |
| Streamlit | UI |
| Docker | Image the Hugging Face Space runs |

## Sessions and correctness

- **Isolation.** Every upload is indexed in its own in-memory Chroma collection, and every conversation gets a random session ID. Uploads are parsed in memory and do not survive a restart. For API uploads over 1 MB, the web framework may buffer the file in a temporary file until the request ends. The sample handbook is shared through a read-only view, and each visitor has separate chat history.
- **Citations.** The judge reads every chunk in full and maps each claim to the chunks that support it. Short claims and list items are included, up to 10 claims. A source counts as verified when it supports at least one claim, so a verified source does not vouch for the whole answer. Claims without support are listed separately, and claims past the tenth are reported as unchecked. Judge errors, malformed replies and empty answers leave sources unverified. The accuracy of the batched check has not been measured.
- **Fusion.** Chunks carry a stable `chunk_id`. Fusion used to match on the first 100 characters, which could merge different chunks that share an opening, such as parts of one split table.

On the table QA set (`python eval/table_qa_eval.py`), table-aware MRR@10 moved from 0.739 to 0.757 and citation hit@1 from 0.607 to 0.643. Recall@5 stayed at 0.893, and the baseline scores did not change. The gain comes from one question (q25) moving from rank 2 to rank 1. Results: [`eval/results/table_qa_20270102_020533.md`](eval/results/table_qa_20270102_020533.md).

## Request path and performance

The app and the API share one pipeline in `src/pipeline.py`.

- **Loaded once.** The embedder, the chat client and the handbook index load once per process. Handbook conversations share that index and keep separate history.
- **Sessions.** Each process holds up to 50 sessions (`MAX_SESSIONS`) and drops one after 30 idle minutes (`SESSION_TTL_S`). When full, the least recently used idle session goes. `DELETE /v1/sessions/{session_id}` ends one early. Removing the uploaded file in the app also ends it.
- **Timeouts.** A model call gets 30 s (`LLM_TIMEOUT_S`) and a request 60 s (`REQUEST_TIMEOUT_S`). A timeout before the answer is ready returns 504. A timeout in the citation check returns the answer with no verified sources.
- **Timing.** Each answer reports milliseconds per stage and the number of model calls, in the API response, the debug panel and the log.

`eval/perf_benchmark.py` sends handbook questions to the API, each as a new conversation, on 4 CPU cores. The stub waits a fixed 100 ms per call and returns the same three-sentence answer. The local model is Qwen2.5-1.5B-Instruct (Q4_K_M). Neither measures Groq.

```bash
git worktree add ../before-checkout 354ebd7
python eval/perf_benchmark.py --model stub --requests 40 --repo ../before-checkout --label before
python eval/perf_benchmark.py --model stub --requests 40 --label after
python eval/perf_benchmark.py --model local --questions 10 --levels "" --repo ../before-checkout --label before
python eval/perf_benchmark.py --model local --questions 10 --levels "" --label after
```

| p50 / p95 ms | Stub before | Stub after | Local before | Local after |
|---|---|---|---|---|
| Setup and overhead | 236.9 / 364.5 | 8.7 / 10.0 | 243.4 / 247.3 | 10.7 / 11.5 |
| Gate | 12.3 / 13.4 | 8.8 / 11.1 | 12.0 / 13.0 | 9.9 / 12.7 |
| Retrieval | 9.6 / 10.8 | 7.5 / 8.8 | 10.4 / 10.6 | 7.7 / 10.3 |
| Generation | 100.1 / 100.1 | 100.1 / 100.1 | 5325.8 / 5614.8 | 5231.3 / 5570.9 |
| Citations | 1100.9 / 1101.1 | 100.2 / 100.2 | 5185.0 / 5272.1 | 5524.1 / 6270.8 |
| Total | 1463.3 / 1658.3 | 225.6 / 228.6 | 10749.0 / 11228.7 | 10615.8 / 11857.4 |
| Model calls per answer (mean) | 12.1 | 2.0 | 6.0 | 2.0 |

The stub columns cover 20 requests and the local columns 10. Runs: stub [before](eval/results/perf_before_stub_20270102_033621.md) and [after](eval/results/perf_after_stub_20270102_033649.md), local [before](eval/results/perf_before_local_20270102_033852.md) and [after](eval/results/perf_after_local_20270102_034059.md).

Load test with the stub, 40 requests per level:

| Concurrency | Req/s before | Req/s after | p95 ms before | p95 ms after | Errors before | Errors after |
|---|---|---|---|---|---|---|
| 1 | 0.68 | 4.39 | 1643 | 230 | 0 | 0 |
| 4 | 2.49 | 14.23 | 1763 | 298 | 0 | 0 |
| 8 | 3.39 | 19.62 | 2930 | 675 | 2 | 0 |
| 16 | 3.76 | 27.52 | 4570 | 608 | 2 | 0 |

Batching cut model calls in both setups. With the local model, the single batched check took about as long as the five short checks it replaced, so total latency barely moved. The stub charges the same for every call, so its speedup is optimistic. Two of the four errors before the change were traced to a stemmer shared across threads. Each thread now has its own.

## How evaluation works

`eval/retrieval_benchmark.py` runs the retrieval code above on BEIR SciFact, a public set with labeled relevant documents. The same 300 queries and 5,183 documents are scored for all six configs. Hybrid latency is dense plus BM25 plus fusion. Hybrid + rerank adds the cross-encoder on that fused list. The script does not call Groq. Paired bootstrap 95% intervals are stored with the point estimates. The handbook is one short PDF, too small for this comparison.

`eval/techqa_benchmark.py` repeats that comparison on TechQA-RAG-Eval, with the extra hybrid-with-whole-IDs config. `eval/scifact_whole_ids.py` scores only hybrid and hybrid with whole IDs on SciFact.

```bash
python eval/retrieval_benchmark.py
```

The tables above are from run `retrieval_benchmark_20261205_180035` (2026-12-05). Those files are unchanged. The SciFact and TechQA runs predate ID-based fusion and have not been rerun.

A later SciFact check of hybrid with whole identifier tokens is in [`eval/results/scifact_whole_ids_20261230_030825.md`](eval/results/scifact_whole_ids_20261230_030825.md). Hybrid nDCG@10 stayed 0.701. Hybrid with whole IDs scored 0.703. The paired difference is +0.002, interval [-0.006, +0.010].

### Technical documents: TechQA-RAG-Eval

The original TechQA release is a technical-support retrieval set, but the public GitHub repo for it currently returns 404 and the full Technote corpus is about 802,000 documents. This project uses [TechQA-RAG-Eval](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval), an Apache-2.0 redistribution of TechQA with gold document labels. Questions and notes contain version numbers, error codes, CVE IDs, and similar identifiers. The download script stores the files under `eval/.cache/techqa` and does not commit them.

```bash
python scripts/download_techqa.py
python eval/techqa_benchmark.py
```

The full corpus has 28,481 documents. Embedding all of them with MiniLM on CPU takes about two hours, so the benchmark uses a fixed subset: every gold document for the 610 answerable questions (496 files), plus distractors shuffled with seed 7 until the corpus has 5,000 documents. The 300 unanswerable questions have no gold document and are left out of the retrieval scores.

Run `techqa_benchmark_20261230_030400`:

| Config | Recall@5 | Recall@20 | MRR@10 | nDCG@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| Dense only | 0.734 | 0.831 | 0.613 | 0.652 | 39 | 1110 |
| BM25 | 0.728 | 0.836 | 0.633 | 0.668 | 176 | 488 |
| Hybrid (RRF) | 0.752 | 0.869 | 0.590 | 0.648 | 236 | 1484 |
| Hybrid with whole IDs | 0.751 | 0.875 | 0.590 | 0.650 | 244 | 1442 |
| Hybrid + rerank | 0.734 | 0.869 | 0.630 | 0.674 | 1612 | 7142 |

Paired bootstrap, 95% CI, from [`eval/results/techqa_benchmark_20261230_030400.md`](eval/results/techqa_benchmark_20261230_030400.md):

- Hybrid vs dense nDCG@10 is -0.004 [-0.026, +0.018]. MRR@10 is -0.023 [-0.047, +0.001]. Recall@5 is +0.018 [-0.008, +0.044]. All three intervals include zero.
- Hybrid vs BM25 MRR@10 is -0.043 [-0.075, -0.011]. That interval excludes zero. BM25 ranks the gold note higher than hybrid on this set.
- Whole identifier tokens vs hybrid nDCG@10 is +0.002 [-0.004, +0.008]. The interval includes zero.
- The cross-encoder on top of hybrid raised nDCG@10 by +0.026 [+0.004, +0.049] and MRR@10 by +0.040 [+0.012, +0.068]. Both intervals exclude zero. Recall@5 changed by -0.018 [-0.048, +0.008]. p50 latency went from 236 ms to 1612 ms.

`eval/golden_qa.json` has 50 questions: 25 straightforward, 10 multi-hop, 7 with no answer in the document, 5 ambiguous, and 3 misconception items (a false premise). Results are under [End-to-end answers](#end-to-end-answers).

`eval/threshold_sweep.py` sweeps the confidence fallback without Groq tokens. The golden set has only 7 no-answer questions, too few for a tuning split and a held-out split, so [`eval/oos_questions.json`](eval/oos_questions.json) adds 24 labeled out-of-scope questions. The threshold is chosen on the tune split. Held-out numbers are the ones to quote. Results are in [`eval/results/threshold_sweep_20261230_015151.md`](eval/results/threshold_sweep_20261230_015151.md).

On the held-out split, threshold 0.13 refused 12/16 no-answer or out-of-scope questions and 0/22 answerable questions (balanced accuracy 0.875). Threshold 0.20 refused 14/16 and 4/22 (balanced accuracy 0.847). The default in `src/confidence.py` is now 0.13.

### End-to-end answers

`eval/e2e_eval.py`, started through `eval/run_eval.py`, runs each question through the gate, hybrid retrieval and the app prompt. The local results use a small model, **Qwen2.5-1.5B-Instruct (Q4_K_M)**, on 4 CPU cores, with answers limited to 200 tokens. The Groq results use the default **`openai/gpt-oss-120b`** and were run on January 1, 2027 (Pacific Time). Both use the same local scorers.

```bash
python eval/run_eval.py --backend local --dataset golden
python eval/run_eval.py --backend local --dataset techqa
```

The local answers were generated before the refusal and correctness scorers were tightened, then rescored with `python eval/run_eval.py --rescore RUN_DIR`.

| Metric | Golden, local Qwen | Golden, Groq gpt-oss-120b | TechQA hybrid, local Qwen | TechQA hybrid, Groq gpt-oss-120b (partial) | TechQA oracle, local Qwen | TechQA oracle, Groq gpt-oss-120b (partial) |
|---|---|---|---|---|---|---|
| Correct | 0.814 (35/43) [0.67, 0.90] | 0.930 (40/43) [0.81, 0.98] | 0.200 (6/30) [0.10, 0.37] | 0.308 (8/26) [0.17, 0.50] | 0.333 (10/30) [0.19, 0.51] | 0.360 (9/25) [0.20, 0.55] |
| Grounded | 0.861 (37/43) [0.73, 0.93] | 0.833 (35/42) [0.69, 0.92] | 0.346 (9/26) [0.19, 0.54] | 0.571 (8/14) [0.33, 0.79] | 0.429 (9/21) [0.24, 0.63] | 0.250 (4/16) [0.10, 0.49] |
| Citation hit | 0.833 (35/42) [0.69, 0.92] | 0.786 (33/42) [0.64, 0.88] | 0.412 (7/17) [0.22, 0.64] | 0.643 (9/14) [0.39, 0.84] | n/a | n/a |
| Citation precision | 0.972 (35/36) [0.92, 1.00] | 0.973 (36/37) [0.92, 1.00] | 0.692 (9/13) [0.36, 1.00] | 0.636 (14/22) [0.36, 0.86] | n/a | n/a |
| Gold source retrieved | 1.000 (43/43) [0.92, 1.00] | 1.000 (43/43) [0.92, 1.00] | 0.900 (27/30) [0.74, 0.97] | 0.885 (23/26) [0.71, 0.96] | 1.000 (30/30) [0.89, 1.00] | 1.000 (25/25) [0.87, 1.00] |
| Refusal recall | 0.857 (6/7) [0.49, 0.97] | 1.000 (7/7) [0.65, 1.00] | 0.550 (11/20) [0.34, 0.74] | n/a | n/a | n/a |
| Refusal precision | 0.857 (6/7) [0.49, 0.97] | 0.875 (7/8) [0.53, 0.98] | 0.458 (11/24) [0.28, 0.65] | n/a | n/a | n/a |
| False refusals | 0.023 (1/43) [0.00, 0.12] | 0.023 (1/43) [0.00, 0.12] | 0.433 (13/30) [0.27, 0.61] | 0.462 (12/26) [0.29, 0.65] | 0.300 (9/30) [0.17, 0.48] | 0.360 (9/25) [0.20, 0.55] |
| Refusals from the gate alone | 0.143 (1/7) [0.03, 0.51] | 0.143 (1/7) [0.03, 0.51] | 0.000 (0/20) [0.00, 0.16] | n/a | n/a | n/a |
| Latency p50 / p95 | 4.67 s / 6.28 s | 0.41 s / 0.58 s | 6.55 s / 17.06 s | 0.66 s / 0.95 s | 5.77 s / 9.50 s | 0.55 s / 0.88 s |

The Groq TechQA run stopped at the daily request limit after 51 of 80 items: 26 hybrid and 25 oracle, all answerable questions. Its columns cover only those items, so they are not directly comparable with the full local TechQA run, and its refusal recall and precision are not available yet.

Brackets are 95% intervals. Per-question results and latencies are in the [golden run](eval/results/e2e/local_qwen2.5-1.5b-instruct-q4-k-m/golden_20270102_025033/report.md) and the [TechQA run](eval/results/e2e/local_qwen2.5-1.5b-instruct-q4-k-m/techqa_20270102_025524/report.md). Groq results are in the [Groq golden run](eval/results/e2e/groq_openai-gpt-oss-120b/golden_20270101_192856/report.md) and the [Groq TechQA run](eval/results/e2e/groq_openai-gpt-oss-120b/techqa_20270101_193609/report.md).

The handbook has only 7 chunks and 5 are retrieved, so its retrieval and citation numbers are easy. TechQA uses a seeded sample of 30 answerable and 20 unanswerable questions over 300 documents. The local model does poorly there. Giving it up to 5 chunks from the gold document (oracle) raised correctness by 0.133 [+0.033, +0.267], and most answers were still wrong or refused. The 0.13 gate, tuned on the handbook, stopped none of the 20 unanswerable TechQA questions.

- **Correctness** averages token recall and two-way entailment from `cross-encoder/nli-deberta-v3-small`. A refused answerable question counts as wrong.
- **Grounding** scores up to 10 sentences of each answer with `lytang/MiniCheck-RoBERTa-Large` and uses the weakest one.
- **Citations** come from the same scorer. Each sentence with support of at least 0.5 cites its best chunk. Hit means one cited chunk is from the gold section or document, over answered questions. This is separate from the app's own citation check, which `--app-citations N` adds for N answers at one model call each.
- **Refusals** are detected with a pattern match. Latency covers the gate, retrieval and generation.

`python eval/validate_scorers.py --save-config` picked the scorers and thresholds on 100 items per dataset and tested them on 100 held-out items, each half positive. On those public human labels, correctness agreed 88% of the time on EVOUNA-NQ (kappa 0.76) and 83% on MOCHA (kappa 0.66). Grounding agreed 79% on RAGTruth QA (kappa 0.58). Citation attribution and refusal detection were not validated, and none of these datasets covers technical support. Details are in [`scorer_validation_20270102_031624.md`](eval/results/scorer_validation_20270102_031624.md).

To run the same eval on Groq with `GROQ_API_KEY` in `.env`:

```bash
python eval/run_eval.py --backend groq --dataset golden   # at most 50 model calls
python eval/run_eval.py --backend groq --dataset techqa   # at most 80 model calls
```

Scoring stays local, so each question and config costs one call, or none when the gate stops it. The local runs made 49 and 80. Requests are paced at 10 per minute and 8,000 tokens per minute (`--rpm` and `--tpm` change this), short 429s are retried, and waits are left out of latency. Both runs together exceed the free plan's 100 requests per day. When a daily limit hits, the run stops, and the same command resumes it later. `--backend` overrides `LLM_BACKEND`, `--dry-run` prints the call count, and `--fresh` starts over. Each model gets its own folder under `eval/results/e2e/`.

The local backend needs `pip install -r requirements-local.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu`. `LLM_BACKEND=local` also switches the app to it.

CI runs `python eval/regression_gate.py`, which scores BM25 and hybrid retrieval on 150 SciFact queries without a generator. It fails when a metric drops more than 0.02 below `eval/gate_baseline.json` and the paired interval is below zero. The older Groq-judged eval still runs with `python eval/run_eval.py`.

### Tables: table-aware ingestion

The default splitter cuts PDFs into 500-character chunks with 50 overlap, which can break a table row across two chunks. Setting `TABLE_AWARE=true` (or passing `table_aware=True`) switches ingestion to `src/table_ingest.py`. pdfplumber finds tables on each page. Text outside the tables still goes through the 500/50 splitter. Each table becomes its own chunk, one line per row with cells joined by ` | `, and a table caption just above it is kept with it. A table longer than 800 characters is split between rows, with the header row repeated on each part. Table chunks carry `source`, `page`, `table_index` (1-based, per page, top to bottom), `row_start` and `row_end`. Row numbers count non-empty rows from 1, including the header. The app and the API show table sources as, for example, `report.pdf, page 12, table 2, rows 4-7`. With the flag off, chunks are exactly the same as before.

`eval/table_qa.json` has 28 questions, each answered by one table row. Each question is labeled with the source PDF, the physical PDF page, the table index on that page, and the row. The PDFs are three NIST Special Publications:

| File | Publication | Status |
|---|---|---|
| `NIST.SP.800-61r2.pdf` | [SP 800-61 Rev. 2, Computer Security Incident Handling Guide](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-61r2.pdf) | NIST publication, states it is not subject to copyright in the United States |
| `NIST.SP.800-63b.pdf` | [SP 800-63B, Digital Identity Guidelines: Authentication and Lifecycle Management](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63b.pdf) | NIST publication, states it is not subject to copyright in the United States |
| `nistspecialpublication800-88r1.pdf` | [SP 800-88 Rev. 1, Guidelines for Media Sanitization](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-88r1.pdf) | NIST publication, states it is not subject to copyright in the United States |

The PDFs are not committed. `scripts/download_table_pdfs.py` downloads them into `eval/.cache/tables` and checks each file's sha256.

`eval/table_qa_eval.py` chunks each PDF both ways and indexes each PDF on its own, like an uploaded PDF in the app. Retrieval is the app default: hybrid dense + BM25 with reciprocal rank fusion, reranker off. It runs on CPU and does not call Groq. A retrieved chunk counts as relevant only if it comes from the gold page and contains the full gold row, compared after lowercasing and dropping punctuation. Citation hit@1 checks the top chunk, and citation hit@5 checks the top 5, so it equals Recall@5 here. Gold row intact is the share of questions where some chunk from the gold page contains the full gold row, regardless of ranking.

```bash
python scripts/download_table_pdfs.py
python eval/table_qa_eval.py
```

Run `table_qa_20261231_112312`, recorded before fusion used chunk IDs:

| Chunking | Recall@5 | MRR@10 | Citation hit@1 | Citation hit@5 | Gold row intact |
|---|---|---|---|---|---|
| Baseline (500/50 chars) | 0.536 | 0.445 | 0.357 | 0.536 | 0.714 |
| Table-aware | 0.893 | 0.739 | 0.607 | 0.893 | 1.000 |

Paired bootstrap, 95% CI on table-aware minus baseline, from [`eval/results/table_qa_20261231_112312.md`](eval/results/table_qa_20261231_112312.md):

- Recall@5: +0.357 [+0.179, +0.536].
- MRR@10: +0.294 [+0.109, +0.482].
- Citation hit@1: +0.250 [+0.036, +0.464].
- Citation hit@5: +0.357 [+0.179, +0.536].

All four intervals exclude zero. With baseline chunking, 20 of the 28 gold rows fit whole inside some chunk on the gold page. With table-aware chunking, all 28 do. Recall@5 was higher with table-aware chunking on 10 questions and lower on none. MRR@10 was lower on 3 questions (q13, q20, q21), where the gold chunk stayed in the top 5 but moved down one or two places.

The default is still the 500/50 splitter, and table-aware ingestion stays behind `TABLE_AWARE=true`. The set is small (28 questions from 3 documents on related security topics), and the 800-character limit for splitting long tables was picked by trying 1500, 1000, 800 and 600 on these same 28 questions, so the intervals are optimistic. Table-aware mode also reads pages with pdfplumber instead of pypdf, so text outside tables is chunked a bit differently too, and that has not been checked on the SciFact or TechQA sets.

## Limitations and next steps

On SciFact, hybrid's gain over dense-only is on nDCG@10 (0.059, interval [+0.039, +0.082]) and MRR@10 (0.064, interval [+0.041, +0.089]). Recall@5 is +0.013, interval [-0.018, +0.044], which includes zero. On TechQA-RAG-Eval the same hybrid vs dense nDCG@10 interval includes zero, and BM25 MRR@10 is higher than hybrid.

Keeping whole identifier tokens did not produce a confidence interval that excludes zero on TechQA or SciFact, so BM25 still splits `ETCH-07` into `etch` and `07` by default.

The cross-encoder on top of hybrid changed SciFact nDCG@10 by +0.000 (interval [-0.025, +0.026]) while p50 latency went from 15 ms to 303 ms. On TechQA it raised nDCG@10 by 0.026, and p50 latency went from 236 ms to 1612 ms. The app and API leave the reranker off unless `USE_RERANKER=true`. Evaluation scripts can still call it.

The held-out threshold split is small (38 questions). 0.13 reduced false refusals and balanced accuracy rose, while correct refusals fell from 14/16 to 12/16.

The answer-quality results come from small samples, and the automatic scorers make mistakes. Next, resume the unfinished TechQA eval on `openai/gpt-oss-120b`.

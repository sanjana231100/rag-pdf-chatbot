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
| GET | `/v1/documents` | List indexed documents |
| GET | `/v1/health` | Health check |
| GET | `/docs` | OpenAPI docs |

```bash
docker compose up
```

Compose starts the API on port 8001 and Streamlit on port 7860.

```bash
pytest
```

The suite mocks Groq and the reranker, and it does not download models.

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

Below 0.13, `src/confidence.py` returns a fallback and does not call the LLM. Otherwise the LLM answers from the retrieved chunks. The citation check sends up to 3 claims from the answer to an LLM-as-judge. Verified and unverified chunks are listed separately.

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

## How evaluation works

`eval/retrieval_benchmark.py` runs the retrieval code above on BEIR SciFact, a public set with labeled relevant documents. The same 300 queries and 5,183 documents are scored for all six configs. Hybrid latency is dense plus BM25 plus fusion. Hybrid + rerank adds the cross-encoder on that fused list. The script does not call Groq. Paired bootstrap 95% intervals are stored with the point estimates. The handbook is one short PDF, too small for this comparison.

`eval/techqa_benchmark.py` repeats that comparison on TechQA-RAG-Eval, with the extra hybrid-with-whole-IDs config. `eval/scifact_whole_ids.py` scores only hybrid and hybrid with whole IDs on SciFact.

```bash
python eval/retrieval_benchmark.py
```

The tables above are from run `retrieval_benchmark_20261205_180035` (2026-12-05). Those files are unchanged.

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

`eval/golden_qa.json` has 50 questions: 25 straightforward, 10 multi-hop, 7 with no answer in the document, 5 ambiguous, and 3 misconception items (a false premise). `eval/run_eval.py` can score answer correctness on answerable questions, refusals, the share of claims supported by the retrieved chunks, and pipeline latency. It checkpoints after every question and resumes after a Groq rate limit. The end-to-end 50-question eval has not been run yet.

```bash
python eval/run_eval.py
```

`eval/threshold_sweep.py` sweeps the confidence fallback without Groq tokens. The golden set has only 7 no-answer questions, too few for a tuning split and a held-out split, so [`eval/oos_questions.json`](eval/oos_questions.json) adds 24 labeled out-of-scope questions. The threshold is chosen on the tune split. Held-out numbers are the ones to quote. Results are in [`eval/results/threshold_sweep_20261230_015151.md`](eval/results/threshold_sweep_20261230_015151.md).

On the held-out split, threshold 0.13 refused 12/16 no-answer or out-of-scope questions and 0/22 answerable questions (balanced accuracy 0.875). Threshold 0.20 refused 14/16 and 4/22 (balanced accuracy 0.847). The default in `src/confidence.py` is now 0.13.

## Limitations and next steps

On SciFact, hybrid's gain over dense-only is on nDCG@10 (0.059, interval [+0.039, +0.082]) and MRR@10 (0.064, interval [+0.041, +0.089]). Recall@5 is +0.013, interval [-0.018, +0.044], which includes zero. On TechQA-RAG-Eval the same hybrid vs dense nDCG@10 interval includes zero, and BM25 MRR@10 is higher than hybrid.

Keeping whole identifier tokens did not produce a confidence interval that excludes zero on TechQA or SciFact, so BM25 still splits `ETCH-07` into `etch` and `07` by default.

The cross-encoder on top of hybrid changed SciFact nDCG@10 by +0.000 (interval [-0.025, +0.026]) while p50 latency went from 15 ms to 303 ms. On TechQA it raised nDCG@10 by 0.026, and p50 latency went from 236 ms to 1612 ms. The app and API leave the reranker off unless `USE_RERANKER=true`. Evaluation scripts can still call it.

The held-out threshold split is small (38 questions). 0.13 reduced false refusals and balanced accuracy rose, while correct refusals fell from 14/16 to 12/16.

Next, run `eval/run_eval.py` before quoting answer quality.

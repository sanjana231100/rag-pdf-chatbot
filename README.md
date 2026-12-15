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

Hybrid retrieval over PDFs. Dense search and BM25 run on the same chunks, reciprocal rank fusion merges them, a cross-encoder rescores the list, low-confidence questions skip the LLM, and a citation check marks which chunks support the answer.

On BEIR SciFact (300 queries, 5,183 documents), hybrid retrieval beats dense-only by 0.059 nDCG@10 (0.642 to 0.701). Fixing the BM25 tokenizer (stemming and stripping punctuation) raised BM25 nDCG@10 from 0.560 to 0.678. Adding the cross-encoder reranker on top of hybrid changed nDCG@10 by +0.000 (interval [-0.025, +0.026]) while p50 latency went from 15 ms to 303 ms.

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
  q[Question] --> gate{"Dense confidence below 0.20"}
  gate -->|yes| fallback[Fallback response]
  gate -->|no| hybrid["Hybrid retrieval<br/>dense + BM25, RRF, top 20"]
  hybrid --> rerank["Cross-encoder<br/>top 5"]
  rerank --> llm["openai/gpt-oss-120b"]
  llm --> cite[Citation check]
  cite --> out[Answer and sources]
```

PDFs are split into chunks of 500 characters with 50 overlap. Dense search uses `sentence-transformers/all-MiniLM-L6-v2`. BM25 tokens are lowercased, stripped of punctuation, and stemmed, so "Cells," and "cell" both become "cell". Reciprocal rank fusion uses k = 60 and keeps 20 candidates. The cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` rescores those pairs and keeps 5.

Below 0.20, `src/confidence.py` returns a fallback and does not call the LLM. Otherwise the LLM answers from the reranked chunks. The citation check sends up to 3 claims from the answer to an LLM-as-judge. Verified and unverified chunks are listed separately.

Upload a PDF, or query the handbook already in the index.

| Piece | Role |
|---|---|
| all-MiniLM-L6-v2 | Dense embeddings, local |
| rank-bm25 | Keyword search |
| ChromaDB | Vector store |
| ms-marco-MiniLM-L-6-v2 | Cross-encoder reranker |
| openai/gpt-oss-120b on Groq | Generator and citation judge |
| LangChain | Retrieval chain |
| FastAPI | Local HTTP API |
| Streamlit | UI |
| Docker | Image the Hugging Face Space runs |

## How evaluation works

`eval/retrieval_benchmark.py` runs the retrieval code above on BEIR SciFact, a public set with labeled relevant documents. The same 300 queries and 5,183 documents are scored for all six configs. Hybrid latency is dense plus BM25 plus fusion. Hybrid + rerank adds the cross-encoder on that fused list. The script does not call Groq. Paired bootstrap 95% intervals are stored with the point estimates. The handbook is one short PDF, too small for this comparison.

```bash
python eval/retrieval_benchmark.py
```

The tables above are from run `retrieval_benchmark_20261205_180035` (2026-12-05).

`eval/golden_qa.json` has 50 questions: 25 straightforward, 10 multi-hop, 7 with no answer in the document, 5 ambiguous, and 3 misconception items (a false premise). `eval/run_eval.py` can score answer correctness on answerable questions, refusals, the share of claims supported by the retrieved chunks, and pipeline latency. It checkpoints after every question and resumes after a Groq rate limit. The end-to-end 50-question eval has not been run yet.

```bash
python eval/run_eval.py
```

`eval/threshold_sweep.py` can sweep the confidence fallback without Groq tokens. No sweep output is committed, so confidence ranges are not reported. The threshold in `src/confidence.py` is 0.20.

## Limitations and next steps

Hybrid's gain over dense-only is on nDCG@10 (0.059, interval [+0.039, +0.082]) and MRR@10 (0.064, interval [+0.041, +0.089]). Recall@5 is +0.013, interval [-0.018, +0.044], which includes zero.

The cross-encoder on top of hybrid changed nDCG@10 by +0.000 (interval [-0.025, +0.026]) while p50 latency went from 15 ms to 303 ms. It was trained on web search queries, so this SciFact result does not say how it behaves on an HR policy. The app still runs it after hybrid retrieval.

Next, run `eval/run_eval.py` before quoting answer quality. Use that run, together with the SciFact latency, to decide whether the cross-encoder stays on the default path.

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

A Retrieval-Augmented Generation system with hybrid search, two-stage reranking, LLM-as-judge citation verification, and an evaluation harness.

**Live demo:** [huggingface.co/spaces/sanjana231100/rag-pdf-chatbot](https://huggingface.co/spaces/sanjana231100/rag-pdf-chatbot) (Streamlit). The Space builds `Dockerfile` and runs `streamlit run app.py` on port 7860. It does not start FastAPI. Knowledge base mode uses the fictional TechCorp handbook in `data/knowledge_base/kb_hr_policy.pdf`. The image indexes that file at build time, and `docker-entrypoint.sh` indexes it again at start only when the Chroma index is missing.

---

## The Problem

Standard RAG demos retrieve chunks using semantic search alone and pass them directly to an LLM. This fails in three ways: exact keyword queries (error codes, IDs, specific terms) get missed by embedding models, all retrieved chunks are treated as equally relevant without re-scoring, and the LLM may cite sources that don't actually support its claims.

This project addresses all three.

---

## Architecture

```
PDF / Knowledge Base
        ↓
   Text Chunks (500 chars, 50 overlap)
        ↓
  ┌─────────────────────────┐
  │   Hybrid Retrieval      │
  │  Semantic (MiniLM)  +   │  → top 20 candidates
  │  BM25 keyword search    │
  │  fused via RRF          │
  └─────────────────────────┘
        ↓
  Cross-encoder Reranker      → top 5 chunks
  (ms-marco-MiniLM-L-6-v2)
        ↓
  Confidence Scoring          → fallback if < 0.20
        ↓
  LLM (GPT-OSS 120B, Groq)   → grounded answer
        ↓
  Citation Verification       → LLM-as-judge per claim
  (LLM-as-judge)
        ↓
  Verified answer + sources
```

---

## Key Features

**Hybrid retrieval** — Dense semantic search (all-MiniLM-L6-v2) and BM25 sparse keyword search run in parallel. Results are fused using Reciprocal Rank Fusion. Semantic search finds conceptually similar chunks; BM25 catches exact keyword matches that embeddings miss. Tokens are lowercased, stripped of punctuation, and stemmed, so "Cells," matches "cell".

**Two-stage reranking** — Hybrid search retrieves 20 candidates. A cross-encoder (ms-marco-MiniLM-L-6-v2) re-scores each (query, chunk) pair together, cutting to the top 5 most relevant. Cross-encoders see the query and chunk together, which can improve precision; see Eval Results for where it helped and where it did not.

**Confidence-based fallback** — Retrieval confidence is scored before calling the LLM. If the score falls below threshold, a structured fallback response is returned instead of hallucinating. This is more useful than a fabricated answer.

**Citation verification** — After generation, each claim is sent to an LLM-as-judge to verify it's actually supported by the cited chunk. Only verified sources appear in the Sources panel.

**Dual mode** — Personal document assistant (user uploads any PDF) and a knowledge base mode. The knowledge base is the sample handbook above, not a private company corpus. In the Docker image it is indexed before the chat starts, so that mode does not ask for an upload.

**FastAPI service layer** — Optional local API with `/v1/ask`, `/v1/ingest`, and `/v1/documents`, plus OpenAPI at `/docs`. Run it with uvicorn or `docker-compose up`. The Hugging Face Space does not serve this API.

**Automated eval framework** — A retrieval benchmark on BEIR SciFact with paired bootstrap confidence intervals, plus a resumable end-to-end eval on a 50-question HR-policy set that scores answer correctness, refusals, and claim-level grounding via LLM-as-judge.

---

## Eval Results

### Retrieval: BEIR SciFact

The retrieval stack was benchmarked on BEIR SciFact (300 test queries, 5,183 documents), a public dataset with labeled relevant documents, using this project's own retrieval code. The table is the rounded summary in `eval/results/retrieval_benchmark_20261205_180035.md`. Unrounded scores and the bootstrap intervals are in `eval/results/retrieval_benchmark_20261205_180035.json`. The HR-policy file is one short PDF, too small for this comparison.

| Config | Recall@5 | Recall@20 | MRR@10 | nDCG@10 | p50 ms |
|---|---|---|---|---|---|
| Dense only | 0.735 | 0.834 | 0.601 | 0.642 | 7 |
| BM25, whitespace tokenizer (old) | 0.616 | 0.737 | 0.524 | 0.560 | 10 |
| BM25, stemmed tokenizer | 0.744 | 0.856 | 0.643 | 0.678 | 8 |
| Hybrid (RRF) | 0.748 | 0.883 | 0.665 | 0.701 | 15 |
| Dense + rerank | 0.740 | 0.834 | 0.651 | 0.682 | 295 |
| Hybrid + rerank (production) | 0.749 | 0.883 | 0.667 | 0.702 | 303 |

Paired bootstrap, 95% CI, from that same file (`*` in the report means the interval excludes zero):
- Stemming and stripping punctuation raised BM25 over the whitespace tokenizer by 0.118 nDCG@10 and 0.129 Recall@5. Both intervals exclude zero.
- Hybrid retrieval beats dense-only by 0.059 nDCG@10 and 0.064 MRR@10. Both intervals exclude zero. Hybrid vs dense Recall@5 is +0.013, and that interval includes zero.
- Adding the cross-encoder on top of hybrid changes nDCG@10 by +0.000 (interval [-0.025, +0.026]). p50 latency goes from 15 ms (hybrid) to 303 ms (hybrid + rerank). The reranker was trained on web search queries, so this SciFact result does not say how it behaves on an HR policy.

Full results: `eval/results/retrieval_benchmark_20261205_180035.md`. To rerun (no Groq tokens needed):

```bash
python eval/retrieval_benchmark.py
```

### End-to-end: 50-question HR-policy set

`eval/golden_qa.json` has 50 questions: 25 straightforward, 10 multi-hop, 7 with no answer in the document, 5 ambiguous, and 3 misconception items (a false premise). Those counts are from that file.

`eval/run_eval.py` can score answer correctness on answerable questions, refusals, the share of claims supported by the retrieved chunks, and pipeline latency. It checkpoints after every question and can resume after a Groq rate limit. No `eval/results/run_*/` progress file or report is in the repo, so end-to-end scores are not listed here. That includes correctness, faithfulness, citation accuracy, fallback counts, and latency.

`eval/threshold_sweep.py` can sweep the confidence fallback without Groq tokens. No sweep output is committed, so confidence ranges are not reported. The threshold in `src/confidence.py` is 0.20. Below that, the app returns the fallback string instead of calling the LLM.

---

## Tech Stack

| Component | Tool |
|---|---|
| Embeddings | all-MiniLM-L6-v2 (HuggingFace, free, local) |
| Sparse search | BM25 via rank-bm25 |
| Vector store | ChromaDB |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| LLM | GPT-OSS 120B via Groq API (free), override with `LLM_MODEL` |
| Orchestration | LangChain v1.x LCEL |
| API | FastAPI + uvicorn (local only) |
| Frontend | Streamlit |
| Deployment | Hugging Face Space runs Streamlit on port 7860. The image user is uid 1000. Chroma is written to `/data/chroma_kb` when `/data` is writable, otherwise `$HOME/chroma_kb` (`/home/user` in the image). `docker-compose.yml` can start Streamlit and FastAPI locally. |

---

## Run Locally

**1. Clone and install:**
```bash
git clone https://github.com/sanjana231100/rag-pdf-chatbot.git
cd rag-pdf-chatbot
pip install -r requirements.txt
```

**2. Set up environment:**
```bash
cp .env.example .env
# Add your GROQ_API_KEY to .env
# Get one free at https://console.groq.com
```

**3. Knowledge base:**
The sample file is already in `data/knowledge_base/kb_hr_policy.pdf`. Docker indexes it for you. For a local venv, run the same script once (no Groq key):
```bash
python scripts/seed_knowledge_base.py
```
The index lands in `/data/chroma_kb` if that directory is writable, otherwise in `$HOME/chroma_kb`. Running the script again does nothing when `chroma.sqlite3` is already there. Answering questions still needs `GROQ_API_KEY`.

**4. Run the Streamlit app:**
```bash
streamlit run app.py
```

**5. Run the API locally (optional, not what the Space runs):**
```bash
uvicorn api.main:app --reload --port 8001
# Docs at http://localhost:8001/docs
```

**6. Run both locally with Docker Compose:**
```bash
docker-compose up
```
Compose overrides the image command and starts FastAPI on port 8001 and Streamlit on port 7860. Both containers still run `docker-entrypoint.sh` first, which fills an empty `chroma_kb` volume from the sample PDF. The Hugging Face Space does not use this compose file. Its command is Streamlit on port 7860, after the same entrypoint.

**7. Run the evals:**
```bash
python eval/retrieval_benchmark.py   # retrieval ablation on BEIR SciFact
python eval/threshold_sweep.py       # fallback threshold sweep
python eval/run_eval.py              # end-to-end eval, resumes after rate limits
```

**8. Run the tests:**
```bash
pytest
```
The suite mocks Groq and the reranker, and it does not download models.

---

## Project Structure

```
rag-pdf-chatbot/
├── app.py                      # Streamlit UI with dual mode
├── Dockerfile
├── docker-entrypoint.sh        # seed the sample handbook, then start Streamlit
├── docker-compose.yml
├── LICENSE
├── requirements.txt
├── pyproject.toml              # pytest and ruff config
├── .github/workflows/ci.yml    # ruff and pytest on Python 3.11
├── api/
│   └── main.py                 # FastAPI service layer
├── src/
│   ├── ingest.py               # PDF loading + chunking
│   ├── vectorstore.py          # ChromaDB build + load
│   ├── hybrid_retriever.py     # BM25 + semantic + RRF fusion
│   ├── reranker.py             # Cross-encoder reranker
│   ├── rag_chain.py            # Conversational RAG chain
│   ├── confidence.py           # Scoring + fallback logic
│   └── citation_verifier.py   # LLM-as-judge verification
├── eval/
│   ├── golden_qa.json          # 50-question dataset
│   ├── run_eval.py             # End-to-end eval runner (resumable)
│   ├── retrieval_benchmark.py  # BEIR SciFact retrieval ablation
│   ├── threshold_sweep.py      # Fallback threshold sweep, no Groq tokens
│   └── results/                # Saved benchmark reports
├── scripts/
│   └── seed_knowledge_base.py  # Knowledge base indexing
├── tests/                      # Offline pytest suite
└── data/
    └── knowledge_base/         # Pre-indexed docs
```

---

## Resume Bullet

> Benchmarked 6 retrieval configurations on BEIR SciFact (300 queries, 5,183 docs) with paired bootstrap confidence intervals. Fixed a BM25 tokenization bug that raised BM25 nDCG@10 from 0.560 to 0.678, which let hybrid retrieval beat dense-only by 0.059 nDCG@10 (0.642 to 0.701). Numbers are from `eval/results/retrieval_benchmark_20261205_180035.md`. The Hugging Face Space runs the Streamlit app from the Dockerfile. FastAPI is local only (uvicorn or docker-compose).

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

A production-grade Retrieval-Augmented Generation system with hybrid search, two-stage reranking, LLM-as-judge citation verification, and an automated evaluation framework.

**Live demo:** [huggingface.co/spaces/sanjana231100/rag-pdf-chatbot](https://huggingface.co/spaces/sanjana231100/rag-pdf-chatbot)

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

**Dual mode** — Personal document assistant (user uploads any PDF) and a pre-indexed knowledge base mode (docs indexed once at setup, always available).

**FastAPI service layer** — REST API with `/v1/ask`, `/v1/ingest`, and `/v1/documents` endpoints. Auto-generated OpenAPI docs at `/docs`.

**Automated eval framework** — A retrieval benchmark on BEIR SciFact with paired bootstrap confidence intervals, plus a resumable end-to-end eval on a 50-question HR-policy set that scores answer correctness, refusals, and claim-level grounding via LLM-as-judge.

---

## Eval Results

### Retrieval: BEIR SciFact

The retrieval stack was benchmarked on BEIR SciFact (300 test queries, 5,183 documents), a public dataset with labeled relevant documents, using this project's own retrieval code. The HR-policy knowledge base is a single 7-chunk PDF, too small for a meaningful retrieval comparison.

| Config | Recall@5 | Recall@20 | MRR@10 | nDCG@10 | p50 ms |
|---|---|---|---|---|---|
| Dense only | 0.735 | 0.834 | 0.601 | 0.642 | 7 |
| BM25, whitespace tokenizer (old) | 0.616 | 0.737 | 0.524 | 0.560 | 10 |
| BM25, stemmed tokenizer | 0.744 | 0.856 | 0.643 | 0.678 | 8 |
| Hybrid (RRF) | 0.748 | 0.883 | 0.665 | 0.701 | 15 |
| Dense + rerank | 0.740 | 0.834 | 0.651 | 0.682 | 295 |
| Hybrid + rerank (production) | 0.749 | 0.883 | 0.667 | 0.702 | 303 |

What the paired bootstrap confidence intervals show:
- Fixing the BM25 tokenizer (strip punctuation, stem) raised BM25 nDCG@10 by 0.118, a clear gain.
- Hybrid retrieval beats dense-only by 0.059 nDCG@10 and 0.064 MRR@10, both clear gains.
- The cross-encoder adds no significant gain on top of hybrid retrieval on SciFact (+0.000 nDCG@10) and costs about 290 ms per query. It was trained on web search queries, so it may still help more on documents like HR policies.
- Recall@5 does not differ significantly between configurations; the gains are in ranking order.

Full results: `eval/results/retrieval_benchmark_20261205_180035.md`. To rerun (no Groq tokens needed):

```bash
python eval/retrieval_benchmark.py
```

### End-to-end: 50-question HR-policy set

`eval/golden_qa.json` has 50 questions across 5 categories: 25 straightforward, 10 multi-hop, 7 with no answer in the document, 5 ambiguous, and 3 built on a false premise. `eval/run_eval.py` measures answer correctness on answerable questions, correct refusals on unanswerable ones, wrongly refused questions, the share of each answer's claims supported by the retrieved chunks, and pipeline latency. It saves progress after every question and resumes after Groq rate limits.

`eval/threshold_sweep.py` checks the confidence fallback without using Groq tokens. On this set, retrieval confidence overlaps heavily between answerable questions (0.135 to 0.474) and unanswerable ones (0.093 to 0.355), so no threshold separates them cleanly. The generator's own "I could not find that information" instruction handles most refusals.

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
| API | FastAPI + uvicorn |
| Frontend | Streamlit |
| Deployment | Docker / HuggingFace Spaces |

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

**3. Seed the knowledge base (optional):**
```bash
# Add PDFs to data/knowledge_base/
python scripts/seed_knowledge_base.py
```

**4. Run the Streamlit app:**
```bash
streamlit run app.py
```

**5. Run the API (optional):**
```bash
uvicorn api.main:app --reload --port 8001
# Docs at http://localhost:8001/docs
```

**6. Run with Docker Compose:**
```bash
docker-compose up
```

**7. Run the evals:**
```bash
python eval/retrieval_benchmark.py   # retrieval ablation on BEIR SciFact
python eval/threshold_sweep.py       # fallback threshold sweep
python eval/run_eval.py              # end-to-end eval, resumes after rate limits
```

---

## Project Structure

```
rag-pdf-chatbot/
├── app.py                      # Streamlit UI with dual mode
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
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
└── data/
    └── knowledge_base/         # Pre-indexed docs
```

---

## Resume Bullet

> Benchmarked 6 retrieval configurations on BEIR SciFact (300 queries, 5.2K docs) with paired bootstrap confidence intervals. Fixed a BM25 tokenization bug that raised BM25 nDCG@10 from 0.560 to 0.678, which let hybrid retrieval beat dense-only by 0.059 nDCG@10 (0.642 to 0.701). Added LLM-as-judge citation verification and a confidence-based fallback, evaluated on a 50-question HR-policy set; shipped as a FastAPI service with PDF ingestion and multi-turn memory, Dockerized on HuggingFace Spaces.

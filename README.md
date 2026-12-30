# CiteRAG — Local Hybrid RAG Engine & Evaluation Lab

![Next.js](https://img.shields.io/badge/Next.js-16-000000?logo=next.js&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20DB-FAISS-0467DF)
![ONNX](https://img.shields.io/badge/Embeddings-BGE--small%20ONNX-8b5cf6)

A core AI/ML portfolio project implementing a **production-style Hybrid Retrieval-Augmented Generation (RAG) engine** with **exact page citations**, **score decomposition**, and a **4-mode retrieval evaluation harness** — running locally on CPU with quantized ONNX embeddings (~67 MB `BAAI/bge-small-en-v1.5`, zero PyTorch/GPU required!).

> **Full Guide:** Read [GUIDE.md](GUIDE.md) for a deep dive into **how it works** (architecture diagram + math), **how to use every page**, **key benefits**, **real-world use cases**, and **interview talking points**.

## Architecture & ML Highlights

- **Document Parsing & Tunable Chunking** — Ingests **PDF** (exact page numbers via `pypdf`), **Markdown**, **TXT**, and **source code** (`.py`, `.ts`, `.tsx`, `.js`) using **Recursive** or **Sentence-boundary** chunking with configurable `chunk_size` and `chunk_overlap`.
- **Dual Retrieval Pipeline**
  - **Sparse Lexical:** `BM25Okapi` (`rank-bm25`) for exact identifiers, error codes, and technical acronyms.
  - **Dense Semantic:** Quantized ONNX `BAAI/bge-small-en-v1.5` embeddings (`fastembed`) indexed in **FAISS `IndexFlatIP`** (cosine similarity), with automatic `TF-IDF + L2` fallback for offline/constrained environments.
- **Reciprocal Rank Fusion (RRF) + Reranker** — Merges sparse and dense rankings via `score = α/(k + rank_dense) + (1 - α)/(k + rank_bm25)` (`k = 60`, tunable `α`) and reranks candidates using cosine similarity, query-term coverage, bigram proximity, and density.
- **Grounded Generation with Citations** — Inline `[1]`, `[2]` citations with exact document title & page number. Automatically uses **Gemini**, **OpenAI**, or **Groq** when a key is configured in `backend/.env`, and falls back transparently to **deterministic extractive synthesis** (`local-extractive`).
- **4-Mode Evaluation Harness (`/eval`)** — Benchmarks **`BM25`** vs **`Dense Vector (FAISS)`** vs **`Hybrid (RRF)`** vs **`Hybrid + Rerank`** side-by-side on **Hit Rate@K**, **MRR**, **Context Precision**, **Faithfulness**, and **Avg Latency (ms)**.

## Demo Credentials

- **Email:** `demo@citerag.ai`
- **Password:** `CiteRAG123!`

Pre-seeded with 4 AI/ML engineering guides and 8 golden evaluation questions so you can run benchmarks immediately.

## Running Locally

```bash
# Terminal 1 — FastAPI Hybrid RAG backend (http://localhost:8000/docs)
cd backend
./.venv/bin/uvicorn app.main:app --reload --port 8000

# Terminal 2 — Next.js frontend (http://localhost:3000)
cd frontend
npm run dev
```

### Run Tests

```bash
cd backend
./.venv/bin/python -m unittest discover -s tests -v
```

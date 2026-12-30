---
title: CiteRAG API
emoji: 🔎
colorFrom: purple
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# CiteRAG Hybrid RAG API (Hugging Face Space)

FastAPI backend powering **CiteRAG** — combining `BM25Okapi`, `FAISS`, quantized ONNX `BAAI/bge-small-en-v1.5` embeddings (`fastembed`), Reciprocal Rank Fusion, reranking, citations, and 4-mode evaluation benchmarks.

## Space Variables / Secrets

Set these in **Space Settings → Variables and secrets**:
- `CORS_ORIGINS` = `https://<your-vercel-app>.vercel.app` *(exact URL, no trailing slash)*
- `SECRET_KEY` = *(strong random string)*
- `GEMINI_API_KEY` *(optional — enables natural-language grounded answers; otherwise uses zero-hallucination extractive synthesis)*
- `DATABASE_URL` *(optional — paste a free Neon PostgreSQL URL for permanent persistence across Space rebuilds; defaults to SQLite)*

## Endpoints
- Health check: `/api/health`
- Interactive Swagger docs: `/docs`

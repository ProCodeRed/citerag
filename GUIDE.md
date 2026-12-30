# CiteRAG — Complete Guide: How It Works, How to Use, Benefits & Use Cases

> **TL;DR:** CiteRAG is a **local, CPU-friendly Hybrid RAG (Retrieval-Augmented Generation) engine** that answers questions strictly from your own documents with **exact page citations `[1]`, `[2]`**, **transparent score decomposition**, and a **built-in 4-mode evaluation harness** to prove retrieval quality mathematically.

---

## 1. How CiteRAG Works (End-to-End Architecture)

```mermaid
flowchart LR
    A["Upload Docs (PDF, MD, TXT, Code)"] --> B["Parser & Page Extractor (pypdf)"]
    B --> C["Chunker (Recursive / Sentence + Overlap)"]
    C --> D["Sparse Index (BM25Okapi)"]
    C --> E["Dense Vector Index (ONNX BGE-small + FAISS)"]
    Q["User Question"] --> D
    Q --> E
    D --> F["Reciprocal Rank Fusion (RRF, tunable alpha)"]
    E --> F
    F --> G["Reranker (Cosine + Coverage + Bigrams + Density)"]
    G --> H["Grounded Answer (Extractive or Gemini/OpenAI/Groq)"]
    H --> I["Inline Citations [1][2] + Faithfulness Score"]
    G --> J["Eval Harness (Hit@K, MRR, Precision, Latency)"]
```

### Step-by-Step Pipeline

1. **Document Parsing & Page Provenance**
   - PDFs are parsed page-by-page using `pypdf`, preserving the exact **page number** for every sentence.
   - Markdown, TXT, Python, TypeScript, and JavaScript files are decoded cleanly (supporting optional `---page---` or form-feed section dividers).

2. **Configurable Chunking**
   - **Recursive splitting (default):** Respects natural document boundaries (`paragraphs → sentences → characters`) so ideas stay intact.
   - **Sentence-boundary splitting:** Groups complete sentences up to `chunk_size`, keeping trailing sentences as `chunk_overlap` so facts spanning chunk borders are never lost.
   - Every chunk stores its `document_id`, `chunk_index`, `page_number`, and estimated token count.

3. **Dual Indexing (Sparse + Dense)**
   - **Sparse Lexical (`BM25Okapi`):** Tokenizes every chunk to match **exact words, acronyms, error codes, function names, and identifiers** (e.g., `pool_pre_ping`, `PSI`, `0.20`).
   - **Dense Semantic (`fastembed` ONNX + `FAISS`):** Converts each chunk into a normalized vector using quantized **`BAAI/bge-small-en-v1.5`** (~67 MB ONNX model — no GPU or PyTorch required!) and stores it in a **FAISS `IndexFlatIP`** index for fast cosine similarity search.
   - *Graceful fallback:* If running offline in CI/constrained environments, it automatically uses L2-normalized **TF-IDF (1–2 gram)** dense vectors.

4. **Reciprocal Rank Fusion (RRF)**
   - Because BM25 scores and cosine similarities live on incompatible scales, CiteRAG merges their **rankings** (not raw scores) using:
     ```text
     RRF(d) = α / (k + rank_dense(d)) + (1 - α) / (k + rank_bm25(d))    (k = 60)
     ```
   - `α = 1.0` favors pure semantic meaning; `α = 0.0` favors exact keyword match; `α = 0.5` balances both.

5. **Reranking Stage (`hybrid_rerank`)**
   - Takes the top candidate pool from RRF (`max(top_k × 3, 12)` chunks) and re-scores each passage on four transparent signals:
     - **38%** Dense semantic cosine similarity
     - **24%** Normalized BM25 lexical relevance
     - **20%** Unique query-term coverage
     - **12%** Exact bigram / phrase proximity
     - **6%** Match density (rewards crisp, focused chunks)

6. **Grounded Generation & Citations**
   - **Without an LLM key (`local-extractive`):** Selects the highest-scoring sentences verbatim from retrieved chunks and attaches inline `[1]`, `[2]` citations — **zero cost, zero hallucination**.
   - **With an LLM key (`GEMINI_API_KEY`, `OPENAI_API_KEY`, or `GROQ_API_KEY`):** Sends *only* the numbered retrieved excerpts with a strict grounding prompt enforcing inline citations.

7. **Faithfulness / Grounding Score**
   - Computes what fraction of content words in the answer are genuinely supported by the retrieved context passages, multiplied by a citation validity factor (checks that `[1]`, `[2]` point to real returned chunks).

8. **4-Mode Evaluation Harness (`/eval`)**
   - Runs every question in your Golden Eval Dataset across all 4 retrieval modes:
     - `BM25 Lexical`
     - `Dense Vector (FAISS)`
     - `Hybrid (BM25 + RRF)`
     - `Hybrid RRF + Rerank`
   - Measures **Hit Rate@K (Recall@K)**, **MRR (Mean Reciprocal Rank)**, **Context Precision**, **Faithfulness**, and **Avg Latency (ms)**.

---

## 2. How to Use CiteRAG

### A. Sign In
- Open **`http://127.0.0.1:3000`** and click **Try Live Demo** (`demo@citerag.ai` / `CiteRAG123!`), or register your own account.
- The demo account comes pre-seeded with **4 AI/ML engineering guides** and **8 golden evaluation questions**.

### B. Upload & Inspect Documents (`/documents`)
1. Go to **Knowledge Base** (`/documents`).
2. Select a `.pdf`, `.md`, `.txt`, `.py`, `.ts`, `.tsx`, or `.js` file.
3. Tune chunking parameters:
   - **Strategy:** `Recursive` (best general default) or `Sentence` (best for prose/papers).
   - **Size:** `400–600` chars for precise factual lookup; `800–1200` chars for broader synthesis.
   - **Overlap:** ~`15%` of chunk size (e.g., `80` chars for `520` size).
4. Click **Ingest**, then click any document on the left to inspect every chunk, page number, and token count on the right.

### C. Ask Grounded Questions (`/studio`)
1. Go to **RAG Q&A Studio** (`/studio`).
2. Type a question (or click a sample question chip) and click **Ask & Cite**.
3. Experiment with the controls:
   - **Mode:** Switch between `BM25`, `Dense`, `Hybrid RRF`, and `Hybrid + Rerank` to see how rankings shift.
   - **RRF `α` Slider:** Slide toward `0.0` for exact ID/acronym queries; slide toward `1.0` for paraphrased questions.
   - **Top-K:** Control how many passages are returned and cited.
   - **Scope Chips:** Restrict retrieval to specific documents (e.g., search *only* one PDF).
4. Click any citation pill (`[1]`, `[2]`) to inspect its exact **Dense**, **BM25**, **RRF**, and **Rerank** scores.

### D. Benchmark Retrieval Quality (`/eval`)
1. Go to **Eval Benchmarks** (`/eval`).
2. Choose **Top-K** (e.g., `3` or `4`) and **RRF `α`**, then click **Run 4-Mode Benchmark**.
3. Compare the grouped bar chart across **Hit@K**, **MRR**, **Context Precision**, and **Faithfulness**, and inspect individual hits/misses in the table below.
4. Add your own **Golden Evaluation Cases** (question + expected doc title + required keywords) whenever you upload new domain documents!

### E. Optional: Enable Natural-Language LLM Answers
Add any one key to `/home/vipin/citerag/backend/.env` *(gitignored)* and restart FastAPI:
```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```
CiteRAG automatically switches `generator_engine` from `local-extractive` to `gemini` (or `openai` / `groq`) while keeping citations grounded in your retrieved chunks.

---

## 3. Key Benefits

| Benefit | Why It Matters |
|---|---|
| **Hybrid beats naive vector-only RAG** | Catches *both* paraphrased intent (FAISS dense) and exact terms/IDs/acronyms (BM25) that embeddings alone frequently miss. |
| **Zero-hallucination verification** | Every answer shows inline `[1][2]` page citations, source excerpts, and a computed **Faithfulness %** score. |
| **Transparent, debuggable math** | Per-chunk **Dense / BM25 / RRF / Rerank** scores eliminate "black box" retrieval debugging. |
| **Measurable evaluation, not guesswork** | Quantifies how chunk size, overlap, `RRF α`, or reranking actually affect **Hit@K, MRR, Precision, and Latency**. |
| **Lightweight local CPU execution** | Quantized **ONNX `BAAI/bge-small-en-v1.5`** runs in ~67 MB disk and ~7 ms per query on CPU — no GPU bills or PyTorch bloat. |
| **Privacy-first by default** | Parsing, chunking, embedding, FAISS search, BM25, and extractive answers all run **100% locally** on your machine. |
| **Strong portfolio & interview signal** | Demonstrates genuine AI systems engineering (IR theory, rank fusion, vector indexing, XAI/eval) rather than a thin API wrapper. |

---

## 4. Real-World Use Cases

1. **Company Policy, HR & SOP Search** — Upload employee handbooks and compliance PDFs; employees get exact cited answers with page references instead of guessing.
2. **Legal & Contract Auditing** — Index NDAs, leases, or vendor agreements to locate specific clauses (termination notice, indemnity caps, renewal dates) with verifiable page citations.
3. **Developer Documentation & Codebase Q&A** — Upload `.py`, `.ts`, `.md` architecture specs and API docs; BM25 finds exact class/env-var names while FAISS finds conceptual explanations.
4. **Academic & Technical Paper Review** — Upload research PDFs, compare chunking strategies, and query equations, hyperparameters, or benchmark findings across multiple papers.
5. **Customer Support Runbook Assistant** — Index troubleshooting guides and error-code catalogs so support agents find exact fixes in milliseconds (with BM25 catching exact codes like `ERR_4012`).
6. **Personal Study & Exam Knowledge Base** — Upload textbooks/notes, build golden eval questions to test retrieval, and synthesize strictly grounded revision summaries.
7. **RAG Tuning & Vendor Benchmarking Lab** — Use `/eval` to prove mathematically whether changing `chunk_size`, `strategy`, or `RRF α` improves MRR before deploying a production RAG system.

---

## 5. Portfolio / Interview Talking Points

- **Why RRF instead of weighted score sum?** *"Cosine similarity lies in `[-1, 1]` while BM25 is unbounded and query-dependent. RRF fuses ranks instead of raw scores, so neither retriever dominates."*
- **Why ONNX `fastembed` instead of PyTorch `sentence-transformers`?** *"On a CPU-only server with constrained RAM, quantized ONNX `bge-small-en-v1.5` delivers near-identical retrieval quality with ~5× smaller memory footprint and ~7 ms FAISS query latency."*
- **How do you prevent `DetachedInstanceError` when caching vector indexes?** *"The per-user index stores immutable `ChunkRecord` dataclasses instead of live SQLAlchemy ORM objects, making index lookups thread-safe across closed DB sessions."*

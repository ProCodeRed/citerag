from sqlalchemy.orm import Session

from .auth import hash_password
from .models import Chunk, Document, EvalCase, User
from .rag_engine import chunk_pages, estimate_tokens, get_embedding_backend, invalidate_user_index

DEMO_EMAIL = "demo@citerag.ai"
DEMO_PASSWORD = "CiteRAG123!"

SEED_DOCS = [
    (
        "Hybrid RAG Architecture Guide",
        "hybrid-rag-guide.md",
        [
            (
                1,
                "Hybrid Retrieval-Augmented Generation (RAG) combines sparse lexical search (BM25) with dense semantic vector search (FAISS cosine similarity). "
                "Dense embeddings excel at paraphrased intent and conceptual similarity, while BM25 excels at exact identifiers, error codes, acronyms, and rare technical terms. "
                "Combining both pipelines prevents retrieval blind spots that commonly affect naive vector-only RAG systems.",
            ),
            (
                2,
                "Reciprocal Rank Fusion (RRF) merges two differently scaled ranking lists without fragile score normalization. "
                "The standard formula assigns score = alpha / (k + rank_dense) + (1 - alpha) / (k + rank_bm25), where smoothing constant k is typically 60. "
                "After RRF selects a candidate pool of 12 to 20 chunks, a reranking stage scores query-term coverage, bigram proximity, and semantic cosine similarity to return the top-K precision passages.",
            ),
            (
                3,
                "Chunking strategy strongly impacts Recall@K and faithfulness. Recursive splitting respects paragraph and sentence boundaries with typical chunk sizes between 400 and 600 characters and 15% overlap so facts are not severed mid-thought. "
                "Production RAG evaluation measures Hit Rate@K, Mean Reciprocal Rank (MRR), Context Precision, Faithfulness (claim grounding against retrieved chunks), and end-to-end p95 latency.",
            ),
        ],
    ),
    (
        "Transformer Attention & Scaling Notes",
        "transformers-notes.md",
        [
            (
                1,
                "Scaled Dot-Product Attention computes softmax((Q K^T) / sqrt(d_k)) V. Dividing by sqrt(d_k) keeps dot-product variance near 1 as head dimension grows, preventing vanishing gradients inside softmax saturation regions. "
                "Multi-head attention projects queries, keys, and values into h parallel subspaces so the model can simultaneously attend to syntactic structure, long-range coreference, and positional semantics.",
            ),
            (
                2,
                "Modern LLMs replace classic absolute sinusoidal encodings with Rotary Positional Embeddings (RoPE), enabling relative distance awareness and better context-length extrapolation. "
                "Grouped-Query Attention (GQA) shares key-value heads across groups of query heads to shrink KV-cache memory bandwidth during autoregressive decoding, dramatically improving serving throughput.",
            ),
            (
                3,
                "Quantization reduces weight precision from FP16 to INT8 or INT4 using calibration datasets or ONNX dynamic quantization. On CPU servers, quantized BGE-small ONNX embeddings (~33 MB) cut RAM footprint by over 5x compared to loading full PyTorch checkpoints while preserving near-identical cosine similarity.",
            ),
        ],
    ),
    (
        "Production MLOps & Model Drift",
        "mlops-drift-handbook.md",
        [
            (
                1,
                "Data drift occurs when the input feature distribution P(X) shifts over time, while concept drift occurs when the relationship P(Y|X) changes due to macro regimes, seasonality, or user behavior. "
                "Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) tests quantify distribution shifts; a PSI above 0.20 typically signals significant drift requiring investigation and retraining.",
            ),
            (
                2,
                "Champion-Challenger deployment gates prevent silent regressions during automated retraining. A newly trained challenger model only replaces the active production champion when its holdout validation metric (such as Macro F1 or AUC-PR) matches or beats the champion threshold. "
                "Every model version should store immutable artifact hashes, training dataset snapshots, feature importances, and rollback metadata.",
            ),
            (
                3,
                "For heavily imbalanced classification such as fraud or phishing detection, accuracy is misleading because predicting the majority class yields 99% accuracy. Teams should optimize Precision-Recall AUC (AUC-PR), focal loss or class weighting, and calibrate decision thresholds against false-positive business cost.",
            ),
        ],
    ),
    (
        "FastAPI & PostgreSQL Scaling Playbook",
        "fastapi-postgres-playbook.md",
        [
            (
                1,
                "In FastAPI production deployments, database connections should enable pool_pre_ping=True to gracefully recover from stale sockets dropped by managed cloud proxies. "
                "Indexing foreign keys such as user_id and timestamp columns keeps dashboard aggregation queries under 5ms even as row counts climb.",
            ),
            (
                2,
                "For low-latency live updates, Server-Sent Events (SSE) push JSON frames over standard HTTP with automatic browser reconnection and zero WebSocket handshake overhead. "
                "When exposing APIs across separate frontend and backend origins (e.g., Vercel + Render), CORSMiddleware must match exact scheme and host without trailing slashes.",
            ),
        ],
    ),
]

SEED_EVAL_CASES = [
    ("How does Reciprocal Rank Fusion combine BM25 and dense rankings?", "Hybrid RAG Architecture Guide", "reciprocal rank fusion,k,rank_dense,rank_bm25"),
    ("Why is BM25 useful alongside dense embeddings?", "Hybrid RAG Architecture Guide", "exact,identifiers,acronyms,paraphrased"),
    ("What metrics evaluate a RAG retrieval pipeline?", "Hybrid RAG Architecture Guide", "hit rate,mrr,faithfulness,precision"),
    ("Why do Transformers divide QK^T by sqrt(d_k)?", "Transformer Attention & Scaling Notes", "variance,softmax,vanishing"),
    ("How does Grouped-Query Attention improve LLM serving?", "Transformer Attention & Scaling Notes", "kv-cache,memory,throughput"),
    ("What PSI threshold signals significant data drift?", "Production MLOps & Model Drift", "psi,0.20,drift"),
    ("Why is accuracy misleading for imbalanced fraud detection?", "Production MLOps & Model Drift", "imbalanced,auc-pr,majority"),
    ("Why enable pool_pre_ping on SQLAlchemy PostgreSQL engines?", "FastAPI & PostgreSQL Scaling Playbook", "pool_pre_ping,stale,connections"),
]


def seed_citerag(db: Session) -> None:
    user = db.query(User).filter(User.email == DEMO_EMAIL).first()
    if not user:
        user = User(
            email=DEMO_EMAIL,
            full_name="Arjun Mehta",
            hashed_password=hash_password(DEMO_PASSWORD),
        )
        db.add(user)
        db.flush()

    if db.query(Document).filter(Document.user_id == user.id).count() == 0:
        backend = get_embedding_backend()
        for title, fname, pages in SEED_DOCS:
            chunks = chunk_pages(pages, chunk_size=520, chunk_overlap=80, strategy="recursive")
            total_chars = sum(len(text) for _, text in pages)
            doc = Document(
                user_id=user.id,
                title=title,
                filename=fname,
                doc_type="md",
                page_count=len(pages),
                chunk_count=len(chunks),
                chunk_size=520,
                chunk_overlap=80,
                strategy="recursive",
                char_count=total_chars,
                embedding_backend=backend,
            )
            db.add(doc)
            db.flush()
            for idx, (page_num, content) in enumerate(chunks):
                db.add(
                    Chunk(
                        document_id=doc.id,
                        user_id=user.id,
                        chunk_index=idx,
                        page_number=page_num,
                        content=content,
                        token_count=estimate_tokens(content),
                    )
                )

    if db.query(EvalCase).filter(EvalCase.user_id == user.id).count() == 0:
        for q, expected_doc, keywords in SEED_EVAL_CASES:
            db.add(
                EvalCase(
                    user_id=user.id,
                    question=q,
                    expected_doc_title=expected_doc,
                    expected_keywords=keywords,
                )
            )

    db.commit()
    invalidate_user_index(user.id)

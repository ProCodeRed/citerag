import io
import math
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import Optional

import faiss
import httpx
import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sqlalchemy.orm import Session

from .config import settings
from .models import Chunk, Document, EvalCase
from .schemas import CitationChunk, ModeBenchmarkMetric, RetrievalMode

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "your", "our", "all", "can",
    "will", "into", "about", "more", "some", "also", "been", "just", "like",
    "what", "when", "where", "which", "while", "how", "why", "does", "did",
    "than", "then", "they", "their", "them", "these", "those", "its", "use",
    "using", "used", "such", "only", "over", "each", "very", "most", "both",
}

MODE_LABELS: dict[RetrievalMode, str] = {
    "bm25": "BM25 Lexical",
    "dense": "Dense Vector (FAISS)",
    "hybrid": "Hybrid (BM25 + RRF)",
    "hybrid_rerank": "Hybrid RRF + Rerank",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_'-]*", text.lower()) if len(t) > 1]


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 2]


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text.split()) * 1.3))


# --- Document Parsing ---
def parse_document_pages(filename: str, raw_bytes: bytes) -> tuple[str, list[tuple[int, str]]]:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((idx, text))
        if not pages:
            raise ValueError("No extractable text found in PDF (scanned image PDFs need OCR).")
        return "pdf", pages

    doc_type = "md" if lower.endswith(".md") else "py" if lower.endswith(".py") else "ts" if lower.endswith((".ts", ".tsx")) else "txt"
    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError("Uploaded file is empty.")

    # Support explicit page dividers (`---page---` or `\f`) or logical sections for Markdown
    if "\f" in text:
        parts = [p.strip() for p in text.split("\f") if p.strip()]
        return doc_type, [(i + 1, p) for i, p in enumerate(parts)]
    if "\n---page---\n" in text:
        parts = [p.strip() for p in text.split("\n---page---\n") if p.strip()]
        return doc_type, [(i + 1, p) for i, p in enumerate(parts)]
    return doc_type, [(1, text)]


# --- Chunking Strategies ---
def _recursive_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if len(cleaned) <= chunk_size:
        return [cleaned] if cleaned else []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            # Flush buffer first, then slice long paragraph on sentence boundaries
            if current:
                chunks.append(current.strip())
                current = ""
            sentences = re.split(r"(?<=[.!?])\s+", para)
            buf = ""
            for s in sentences:
                if len(buf) + len(s) + 1 <= chunk_size:
                    buf = f"{buf} {s}".strip()
                else:
                    if buf:
                        chunks.append(buf)
                    if len(s) > chunk_size:
                        step = max(chunk_size - chunk_overlap, 50)
                        for start in range(0, len(s), step):
                            piece = s[start : start + chunk_size].strip()
                            if piece:
                                chunks.append(piece)
                        buf = ""
                    else:
                        buf = s
            if buf:
                chunks.append(buf)
        elif len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}".strip()
        else:
            if current:
                chunks.append(current.strip())
            overlap_tail = current[-chunk_overlap:].strip() if (chunk_overlap > 0 and current) else ""
            current = f"{overlap_tail}\n\n{para}".strip() if overlap_tail else para

    if current:
        chunks.append(current.strip())
    return chunks


def _sentence_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for s in sentences:
        if buf and buf_len + len(s) + 1 > chunk_size:
            chunks.append(" ".join(buf))
            # Retain trailing sentences up to overlap length
            keep: list[str] = []
            keep_len = 0
            for prev in reversed(buf):
                if keep_len + len(prev) <= chunk_overlap:
                    keep.insert(0, prev)
                    keep_len += len(prev) + 1
                else:
                    break
            buf = keep
            buf_len = keep_len
        buf.append(s)
        buf_len += len(s) + 1
    if buf:
        chunks.append(" ".join(buf))
    return chunks


def chunk_pages(
    pages: list[tuple[int, str]],
    chunk_size: int = 500,
    chunk_overlap: int = 80,
    strategy: str = "recursive",
) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    splitter = _sentence_split if strategy == "sentence" else _recursive_split
    for page_num, page_text in pages:
        for ch in splitter(page_text, chunk_size, chunk_overlap):
            if len(ch.strip()) >= 20:
                out.append((page_num, ch.strip()))
    return out


# --- Lightweight Embedding Engine (ONNX FastEmbed or TF-IDF fallback) ---
_EMBED_LOCK = threading.Lock()
_FASTEMBED_INSTANCE = None
_FASTEMBED_FAILED = False


def get_embedding_backend() -> str:
    global _FASTEMBED_INSTANCE, _FASTEMBED_FAILED
    pref = settings.EMBEDDING_BACKEND
    if pref == "tfidf":
        return "tfidf"
    if _FASTEMBED_INSTANCE is not None:
        return "fastembed"
    if _FASTEMBED_FAILED and pref == "auto":
        return "tfidf"
    with _EMBED_LOCK:
        if _FASTEMBED_INSTANCE is not None:
            return "fastembed"
        if _FASTEMBED_FAILED:
            return "tfidf"
        try:
            from fastembed import TextEmbedding
            _FASTEMBED_INSTANCE = TextEmbedding(model_name=settings.FASTEMBED_MODEL)
            return "fastembed"
        except Exception:
            _FASTEMBED_FAILED = True
            return "tfidf"


def _embed_fastembed(texts: list[str]) -> np.ndarray:
    vecs = list(_FASTEMBED_INSTANCE.embed(texts))
    mat = np.vstack(vecs).astype("float32")
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


@dataclass
class ChunkRecord:
    id: int
    document_id: int
    chunk_index: int
    page_number: int
    content: str
    token_count: int


@dataclass
class UserSearchIndex:
    chunk_ids: list[int]
    chunks: list[ChunkRecord]
    doc_titles: dict[int, tuple[str, str]]  # doc_id -> (title, filename)
    backend: str
    faiss_index: faiss.IndexFlatIP
    bm25: BM25Okapi
    corpus_tokens: list[list[str]]
    tfidf_vectorizer: Optional[TfidfVectorizer] = None


_INDEX_CACHE: dict[int, UserSearchIndex] = {}
_INDEX_LOCK = threading.Lock()


def invalidate_user_index(user_id: int) -> None:
    with _INDEX_LOCK:
        _INDEX_CACHE.pop(user_id, None)


def get_or_build_index(db: Session, user_id: int) -> Optional[UserSearchIndex]:
    with _INDEX_LOCK:
        cached = _INDEX_CACHE.get(user_id)
        if cached is not None:
            return cached

    docs = db.query(Document).filter(Document.user_id == user_id).all()
    if not docs:
        return None
    doc_titles = {d.id: (d.title, d.filename) for d in docs}
    chunks = (
        db.query(Chunk)
        .filter(Chunk.user_id == user_id)
        .order_by(Chunk.document_id.asc(), Chunk.chunk_index.asc())
        .all()
    )
    if not chunks:
        return None

    texts = [c.content for c in chunks]
    corpus_tokens = [tokenize(t) or ["empty"] for t in texts]
    bm25 = BM25Okapi(corpus_tokens)

    backend = get_embedding_backend()
    vectorizer: Optional[TfidfVectorizer] = None

    if backend == "fastembed":
        try:
            vectors = _embed_fastembed(texts)
        except Exception:
            backend = "tfidf"

    if backend == "tfidf":
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=4096)
        sparse = vectorizer.fit_transform(texts)
        vectors = sparse.toarray().astype("float32")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vectors = vectors / norms

    dim = vectors.shape[1]
    faiss_index = faiss.IndexFlatIP(dim)
    faiss_index.add(vectors)

    records = [
        ChunkRecord(
            id=c.id,
            document_id=c.document_id,
            chunk_index=c.chunk_index,
            page_number=c.page_number,
            content=c.content,
            token_count=c.token_count,
        )
        for c in chunks
    ]
    idx_obj = UserSearchIndex(
        chunk_ids=[r.id for r in records],
        chunks=records,
        doc_titles=doc_titles,
        backend=backend,
        faiss_index=faiss_index,
        bm25=bm25,
        corpus_tokens=corpus_tokens,
        tfidf_vectorizer=vectorizer,
    )
    with _INDEX_LOCK:
        _INDEX_CACHE[user_id] = idx_obj
    return idx_obj


def _rerank_score(query: str, chunk_text: str, dense_score: float, bm25_norm: float) -> float:
    q_tokens = content_tokens(query)
    if not q_tokens:
        return dense_score
    c_tokens = content_tokens(chunk_text)
    c_set = set(c_tokens)

    # Term coverage
    coverage = sum(1 for t in set(q_tokens) if t in c_set) / max(len(set(q_tokens)), 1)

    # Bigram / exact phrase proximity boost
    q_bigrams = {f"{a} {b}" for a, b in zip(q_tokens, q_tokens[1:])}
    c_bigrams = {f"{a} {b}" for a, b in zip(c_tokens, c_tokens[1:])}
    bigram_hit = (len(q_bigrams & c_bigrams) / len(q_bigrams)) if q_bigrams else 0.0

    # Density boost (reward concise focused passages)
    tf_counts = Counter(c_tokens)
    hits = sum(min(tf_counts[t], 3) for t in set(q_tokens))
    density = min(hits / max(len(c_tokens) ** 0.45, 1.0), 1.0)

    return float(
        0.38 * max(dense_score, 0.0)
        + 0.24 * bm25_norm
        + 0.20 * coverage
        + 0.12 * bigram_hit
        + 0.06 * density
    )


def retrieve(
    db: Session,
    user_id: int,
    question: str,
    *,
    mode: RetrievalMode = "hybrid_rerank",
    top_k: int = 4,
    rrf_alpha: float = 0.5,
    doc_ids: Optional[list[int]] = None,
) -> tuple[list[CitationChunk], float, str]:
    t0 = time.perf_counter()
    index = get_or_build_index(db, user_id)
    if index is None:
        return [], 0.0, get_embedding_backend()

    n = len(index.chunks)
    allowed_set = set(doc_ids) if doc_ids else None

    # 1. Dense vector scores via FAISS IndexFlatIP
    if index.backend == "fastembed":
        q_vec = _embed_fastembed([question])
    else:
        q_vec = index.tfidf_vectorizer.transform([question]).toarray().astype("float32")
        norm = np.linalg.norm(q_vec, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        q_vec = q_vec / norm

    dense_sims, dense_idxs = index.faiss_index.search(q_vec, n)
    dense_scores = np.zeros(n, dtype="float32")
    for rank_i, doc_i in enumerate(dense_idxs[0]):
        if 0 <= doc_i < n:
            dense_scores[doc_i] = float(dense_sims[0][rank_i])

    # 2. Sparse lexical scores via BM25Okapi
    q_toks = tokenize(question) or ["empty"]
    bm25_raw = np.array(index.bm25.get_scores(q_toks), dtype="float32")
    bm25_max = float(bm25_raw.max()) if bm25_raw.size and float(bm25_raw.max()) > 0 else 1.0
    bm25_norm = np.clip(bm25_raw / bm25_max, 0.0, 1.0)

    # Filter indices if user restricted to specific documents
    valid_idxs = [
        i for i in range(n)
        if (allowed_set is None or index.chunks[i].document_id in allowed_set)
    ]
    if not valid_idxs:
        return [], round((time.perf_counter() - t0) * 1000, 2), index.backend

    # Rank orderings for RRF
    dense_order = sorted(valid_idxs, key=lambda i: dense_scores[i], reverse=True)
    bm25_order = sorted(valid_idxs, key=lambda i: bm25_raw[i], reverse=True)
    dense_rank = {idx: r + 1 for r, idx in enumerate(dense_order)}
    bm25_rank = {idx: r + 1 for r, idx in enumerate(bm25_order)}

    k_rrf = 60.0
    rrf_scores: dict[int, float] = {}
    for i in valid_idxs:
        rrf_scores[i] = (
            rrf_alpha / (k_rrf + dense_rank[i])
            + (1.0 - rrf_alpha) / (k_rrf + bm25_rank[i])
        )

    if mode == "bm25":
        chosen = bm25_order[:top_k]
        final_map = {i: float(bm25_norm[i]) for i in chosen}
        rerank_map = {i: 0.0 for i in chosen}
    elif mode == "dense":
        chosen = dense_order[:top_k]
        final_map = {i: float(dense_scores[i]) for i in chosen}
        rerank_map = {i: 0.0 for i in chosen}
    elif mode == "hybrid":
        chosen = sorted(valid_idxs, key=lambda i: rrf_scores[i], reverse=True)[:top_k]
        final_map = {i: float(rrf_scores[i]) for i in chosen}
        rerank_map = {i: 0.0 for i in chosen}
    else:  # hybrid_rerank
        pool = sorted(valid_idxs, key=lambda i: rrf_scores[i], reverse=True)[: max(top_k * 3, 12)]
        rerank_map = {
            i: _rerank_score(question, index.chunks[i].content, float(dense_scores[i]), float(bm25_norm[i]))
            for i in pool
        }
        chosen = sorted(pool, key=lambda i: rerank_map[i], reverse=True)[:top_k]
        final_map = {i: float(rerank_map[i]) for i in chosen}

    citations: list[CitationChunk] = []
    for rank, i in enumerate(chosen, start=1):
        ch = index.chunks[i]
        title, fname = index.doc_titles.get(ch.document_id, ("Document", "doc"))
        citations.append(
            CitationChunk(
                rank=rank,
                chunk_id=ch.id,
                document_id=ch.document_id,
                doc_title=title,
                filename=fname,
                page_number=ch.page_number,
                chunk_index=ch.chunk_index,
                content=ch.content,
                dense_score=round(float(dense_scores[i]), 4),
                bm25_score=round(float(bm25_norm[i]), 4),
                rrf_score=round(float(rrf_scores[i]), 4),
                rerank_score=round(float(rerank_map.get(i, 0.0)), 4),
                final_score=round(float(final_map[i]), 4),
            )
        )

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return citations, latency_ms, index.backend


# --- Grounded Answer Synthesis ---
def _resolve_generator() -> Optional[tuple[str, str, str, str]]:
    choice = settings.AI_PROVIDER
    if choice == "local":
        return None
    opts = {
        "openai": ("openai", "https://api.openai.com/v1/chat/completions", settings.OPENAI_MODEL, settings.OPENAI_API_KEY) if settings.OPENAI_API_KEY else None,
        "gemini": ("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", settings.GEMINI_MODEL, settings.GEMINI_API_KEY) if settings.GEMINI_API_KEY else None,
        "groq": ("groq", "https://api.groq.com/openai/v1/chat/completions", settings.GROQ_MODEL, settings.GROQ_API_KEY) if settings.GROQ_API_KEY else None,
    }
    if choice in opts:
        return opts[choice]
    for k in ("gemini", "openai", "groq"):
        if opts[k]:
            return opts[k]
    return None


def active_generator_label() -> str:
    g = _resolve_generator()
    return g[0] if g else "local-extractive"


def _extractive_answer(question: str, citations: list[CitationChunk]) -> str:
    if not citations:
        return "No relevant passages were found in your indexed documents. Upload a PDF, Markdown, or text file first."
    q_set = set(content_tokens(question))
    scored_sents: list[tuple[float, int, str]] = []
    for c in citations:
        for sent in re.split(r"(?<=[.!?])\s+|\n+", c.content):
            s = sent.strip()
            if len(s) < 25:
                continue
            s_toks = content_tokens(s)
            overlap = len(q_set & set(s_toks)) / max(len(q_set), 1)
            score = overlap * 0.75 + max(c.final_score, 0.0) * 0.25
            scored_sents.append((score, c.rank, s))

    scored_sents.sort(key=lambda x: x[0], reverse=True)
    picked: list[str] = []
    seen = set()
    for _, rank, sent in scored_sents:
        key = sent[:60].lower()
        if key in seen:
            continue
        seen.add(key)
        picked.append(f"{sent} [{rank}]")
        if len(picked) >= 3:
            break

    if not picked:
        top = citations[0]
        return f"{top.content[:280].strip()}... [{top.rank}]"
    return " ".join(picked)


def compute_faithfulness(answer: str, citations: list[CitationChunk]) -> float:
    if not citations or not answer.strip():
        return 0.0
    ans_toks = set(content_tokens(answer))
    if not ans_toks:
        return 0.0
    ctx_toks = set()
    for c in citations:
        ctx_toks.update(content_tokens(c.content))
    token_grounding = len(ans_toks & ctx_toks) / len(ans_toks)
    cited_nums = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    valid_nums = {c.rank for c in citations}
    citation_bonus = 1.0 if (cited_nums and cited_nums.issubset(valid_nums)) else 0.75
    return round(min(token_grounding * citation_bonus, 1.0), 4)


async def generate_grounded_answer(
    question: str,
    citations: list[CitationChunk],
) -> tuple[str, str, float]:
    if not citations:
        return _extractive_answer(question, citations), "local-extractive", 0.0

    gen = _resolve_generator()
    if gen is None:
        ans = _extractive_answer(question, citations)
        return ans, "local-extractive", compute_faithfulness(ans, citations)

    name, url, model, key = gen
    context_block = "\n\n".join(
        f"[{c.rank}] ({c.doc_title}, p.{c.page_number}): {c.content}" for c in citations
    )
    sys_prompt = (
        "You are CiteRAG, a strictly grounded technical assistant. "
        "Answer the question ONLY using the numbered source excerpts provided. "
        "Cite supporting facts inline with [1], [2], etc. "
        "If the context does not contain the answer, say so honestly."
    )
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                url,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": f"Sources:\n{context_block}\n\nQuestion: {question}"},
                    ],
                    "temperature": 0.2,
                },
            )
            resp.raise_for_status()
            ans = resp.json()["choices"][0]["message"]["content"].strip()
            if ans:
                return ans, name, compute_faithfulness(ans, citations)
    except Exception:
        pass

    ans = _extractive_answer(question, citations)
    return ans, "local-extractive", compute_faithfulness(ans, citations)


# --- Evaluation Harness ---
def run_eval_benchmark(
    db: Session,
    user_id: int,
    cases: list[EvalCase],
    top_k: int = 4,
    rrf_alpha: float = 0.5,
) -> tuple[list[ModeBenchmarkMetric], str]:
    modes: list[RetrievalMode] = ["bm25", "dense", "hybrid", "hybrid_rerank"]
    backend_used = get_embedding_backend()
    metrics: list[ModeBenchmarkMetric] = []

    for mode in modes:
        hits = 0
        mrr_sum = 0.0
        prec_sum = 0.0
        faith_sum = 0.0
        lat_sum = 0.0
        per_case: list[dict] = []

        for case in cases:
            citations, lat_ms, backend_used = retrieve(
                db, user_id, case.question, mode=mode, top_k=top_k, rrf_alpha=rrf_alpha
            )
            lat_sum += lat_ms

            expected_doc = case.expected_doc_title.lower().strip()
            keywords = [k.strip().lower() for k in case.expected_keywords.split(",") if k.strip()]

            def _is_relevant(c: CitationChunk) -> bool:
                doc_match = expected_doc in c.doc_title.lower()
                if not keywords:
                    return doc_match
                c_low = c.content.lower()
                kw_match = any(kw in c_low for kw in keywords)
                return doc_match and kw_match

            first_hit_rank: Optional[int] = None
            rel_count = 0
            for c in citations:
                if _is_relevant(c):
                    rel_count += 1
                    if first_hit_rank is None:
                        first_hit_rank = c.rank

            hit = first_hit_rank is not None
            if hit:
                hits += 1
                mrr_sum += 1.0 / first_hit_rank
            prec = rel_count / max(len(citations), 1)
            prec_sum += prec

            ans = _extractive_answer(case.question, citations)
            faith = compute_faithfulness(ans, citations)
            faith_sum += faith

            per_case.append(
                {
                    "question": case.question,
                    "expected_doc": case.expected_doc_title,
                    "hit": hit,
                    "first_hit_rank": first_hit_rank,
                    "precision": round(prec, 3),
                    "faithfulness": round(faith, 3),
                    "latency_ms": lat_ms,
                }
            )

        denom = max(len(cases), 1)
        metrics.append(
            ModeBenchmarkMetric(
                mode=mode,
                label=MODE_LABELS[mode],
                hit_rate_at_k=round(hits / denom, 4),
                mrr=round(mrr_sum / denom, 4),
                context_precision=round(prec_sum / denom, 4),
                avg_faithfulness=round(faith_sum / denom, 4),
                avg_latency_ms=round(lat_sum / denom, 2),
                per_case=per_case,
            )
        )

    return metrics, backend_used

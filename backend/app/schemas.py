from datetime import datetime
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, EmailStr, Field

RetrievalMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]
ChunkStrategy = Literal["recursive", "sentence"]


class UserRegister(BaseModel):
    email: EmailStr
    full_name: str = Field(..., min_length=2, max_length=120)
    password: str = Field(..., min_length=6, max_length=128)


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    email: EmailStr
    full_name: str
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    title: str
    filename: str
    doc_type: str
    page_count: int
    chunk_count: int
    chunk_size: int
    chunk_overlap: int
    strategy: str
    char_count: int
    embedding_backend: str
    created_at: datetime


class ChunkOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    document_id: int
    chunk_index: int
    page_number: int
    content: str
    token_count: int


class CitationChunk(BaseModel):
    rank: int
    chunk_id: int
    document_id: int
    doc_title: str
    filename: str
    page_number: int
    chunk_index: int
    content: str
    dense_score: float
    bm25_score: float
    rrf_score: float
    rerank_score: float
    final_score: float


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    mode: RetrievalMode = "hybrid_rerank"
    top_k: int = Field(4, ge=1, le=10)
    rrf_alpha: float = Field(0.5, ge=0.0, le=1.0)  # weight toward dense vs bm25
    doc_ids: Optional[list[int]] = None


class QueryResponseOut(BaseModel):
    id: int
    question: str
    mode: RetrievalMode
    answer: str
    citations: list[CitationChunk]
    faithfulness_score: float
    latency_ms: float
    embedding_backend: str
    generator_engine: str
    created_at: datetime


class QueryHistoryItem(BaseModel):
    id: int
    question: str
    mode: str
    answer: str
    faithfulness: float
    latency_ms: float
    generator_engine: str
    citations: list[CitationChunk]
    created_at: datetime


class EvalCaseCreate(BaseModel):
    question: str = Field(..., min_length=4, max_length=500)
    expected_doc_title: str = Field(..., min_length=1, max_length=200)
    expected_keywords: str = Field("", max_length=400)
    reference_answer: str = Field("", max_length=1000)


class EvalCaseOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    question: str
    expected_doc_title: str
    expected_keywords: str
    reference_answer: str
    created_at: datetime


class ModeBenchmarkMetric(BaseModel):
    mode: RetrievalMode
    label: str
    hit_rate_at_k: float
    mrr: float
    context_precision: float
    avg_faithfulness: float
    avg_latency_ms: float
    per_case: list[dict]


class EvalRunRequest(BaseModel):
    top_k: int = Field(4, ge=1, le=10)
    rrf_alpha: float = Field(0.5, ge=0.0, le=1.0)


class EvalRunOut(BaseModel):
    id: int
    top_k: int
    num_cases: int
    embedding_backend: str
    results: list[ModeBenchmarkMetric]
    created_at: datetime


class OverviewOut(BaseModel):
    documents_count: int
    chunks_count: int
    queries_count: int
    eval_cases_count: int
    embedding_backend: str
    embedding_model: str
    generator_engine: str
    latest_eval: Optional[EvalRunOut] = None
    documents: list[DocumentOut]

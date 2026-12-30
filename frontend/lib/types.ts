export type RetrievalMode = "bm25" | "dense" | "hybrid" | "hybrid_rerank";

export interface User {
  id: number;
  email: string;
  full_name: string;
  created_at: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  user: User;
}

export interface RagDocument {
  id: number;
  title: string;
  filename: string;
  doc_type: string;
  page_count: number;
  chunk_count: number;
  chunk_size: number;
  chunk_overlap: number;
  strategy: string;
  char_count: number;
  embedding_backend: string;
  created_at: string;
}

export interface ChunkItem {
  id: number;
  document_id: number;
  chunk_index: number;
  page_number: number;
  content: string;
  token_count: int;
}

type int = number;

export interface CitationChunk {
  rank: number;
  chunk_id: number;
  document_id: number;
  doc_title: string;
  filename: string;
  page_number: number;
  chunk_index: number;
  content: string;
  dense_score: number;
  bm25_score: number;
  rrf_score: number;
  rerank_score: number;
  final_score: number;
}

export interface QueryResponse {
  id: number;
  question: string;
  mode: RetrievalMode;
  answer: string;
  citations: CitationChunk[];
  faithfulness_score: number;
  latency_ms: number;
  embedding_backend: string;
  generator_engine: string;
  created_at: string;
}

export interface QueryHistoryItem {
  id: number;
  question: string;
  mode: string;
  answer: string;
  faithfulness: number;
  latency_ms: number;
  generator_engine: string;
  citations: CitationChunk[];
  created_at: string;
}

export interface EvalCase {
  id: number;
  question: string;
  expected_doc_title: string;
  expected_keywords: string;
  reference_answer: string;
  created_at: string;
}

export interface ModeBenchmarkMetric {
  mode: RetrievalMode;
  label: string;
  hit_rate_at_k: number;
  mrr: number;
  context_precision: number;
  avg_faithfulness: number;
  avg_latency_ms: number;
  per_case: {
    question: string;
    expected_doc: string;
    hit: boolean;
    first_hit_rank: number | null;
    precision: number;
    faithfulness: number;
    latency_ms: number;
  }[];
}

export interface EvalRun {
  id: number;
  top_k: number;
  num_cases: number;
  embedding_backend: string;
  results: ModeBenchmarkMetric[];
  created_at: string;
}

export interface Overview {
  documents_count: number;
  chunks_count: number;
  queries_count: number;
  eval_cases_count: number;
  embedding_backend: string;
  embedding_model: string;
  generator_engine: string;
  latest_eval: EvalRun | null;
  documents: RagDocument[];
}

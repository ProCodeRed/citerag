import type {
  ChunkItem,
  EvalCase,
  EvalRun,
  Overview,
  QueryHistoryItem,
  QueryResponse,
  RagDocument,
  RetrievalMode,
  TokenResponse,
  User,
} from "./types";

const API_BASE = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/+$/, "");
const TOKEN_KEY = "citerag_token";

export function getStoredToken(): string | null {
  if (typeof window === "undefined") return null;
  return localStorage.getItem(TOKEN_KEY);
}
export function setStoredToken(token: string): void {
  if (typeof window !== "undefined") localStorage.setItem(TOKEN_KEY, token);
}
export function clearStoredToken(): void {
  if (typeof window !== "undefined") localStorage.removeItem(TOKEN_KEY);
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const token = getStoredToken();
  const isForm = options.body instanceof FormData;
  const headers: Record<string, string> = {
    ...(isForm ? {} : { "Content-Type": "application/json" }),
    ...(options.headers as Record<string, string> | undefined),
  };
  if (token) headers["Authorization"] = `Bearer ${token}`;

  const res = await fetch(`${API_BASE}${path}`, { ...options, headers, cache: "no-store" });
  if (res.status === 204) return undefined as T;
  let data: unknown = null;
  try {
    data = await res.json();
  } catch {
    data = null;
  }
  if (!res.ok) {
    const detail =
      data && typeof data === "object" && "detail" in data
        ? String((data as { detail: unknown }).detail)
        : `Request failed (${res.status})`;
    if (res.status === 401 && typeof window !== "undefined") clearStoredToken();
    throw new Error(detail);
  }
  return data as T;
}

export const api = {
  login: (email: string, password: string) =>
    request<TokenResponse>("/api/auth/login", { method: "POST", body: JSON.stringify({ email, password }) }),
  register: (email: string, full_name: string, password: string) =>
    request<TokenResponse>("/api/auth/register", { method: "POST", body: JSON.stringify({ email, full_name, password }) }),
  me: () => request<User>("/api/auth/me"),

  getOverview: () => request<Overview>("/api/overview"),
  listDocuments: () => request<RagDocument[]>("/api/documents"),
  listChunks: (docId: number) => request<ChunkItem[]>(`/api/documents/${docId}/chunks`),
  uploadDocument: (formData: FormData) =>
    request<RagDocument>("/api/documents/upload", { method: "POST", body: formData }),
  deleteDocument: (docId: number) =>
    request<void>(`/api/documents/${docId}`, { method: "DELETE" }),

  query: (payload: {
    question: string;
    mode: RetrievalMode;
    top_k: number;
    rrf_alpha: number;
    doc_ids?: number[];
  }) => request<QueryResponse>("/api/query", { method: "POST", body: JSON.stringify(payload) }),
  getHistory: () => request<QueryHistoryItem[]>("/api/query/history"),
  clearHistory: () => request<void>("/api/query/history", { method: "DELETE" }),

  listEvalCases: () => request<EvalCase[]>("/api/eval/cases"),
  createEvalCase: (payload: {
    question: string;
    expected_doc_title: string;
    expected_keywords: string;
    reference_answer?: string;
  }) => request<EvalCase>("/api/eval/cases", { method: "POST", body: JSON.stringify(payload) }),
  deleteEvalCase: (id: number) => request<void>(`/api/eval/cases/${id}`, { method: "DELETE" }),
  runEval: (top_k = 4, rrf_alpha = 0.5) =>
    request<EvalRun>("/api/eval/run", { method: "POST", body: JSON.stringify({ top_k, rrf_alpha }) }),
  listEvalRuns: () => request<EvalRun[]>("/api/eval/runs"),
};

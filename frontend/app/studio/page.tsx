"use client";

import { FormEvent, useCallback, useEffect, useState } from "react";
import { Clock, FileText, Search, ShieldCheck, SlidersHorizontal, Sparkles, Trash2 } from "lucide-react";
import { AppShell } from "@/components/AppShell";
import { api } from "@/lib/api";
import { useAuth } from "@/lib/providers";
import type { Overview, QueryHistoryItem, QueryResponse, RetrievalMode } from "@/lib/types";

const MODES: { id: RetrievalMode; label: string; desc: string }[] = [
  { id: "bm25", label: "BM25", desc: "Sparse lexical" },
  { id: "dense", label: "Dense", desc: "FAISS cosine" },
  { id: "hybrid", label: "Hybrid RRF", desc: "BM25 + FAISS" },
  { id: "hybrid_rerank", label: "Hybrid + Rerank", desc: "Full pipeline" },
];

const SAMPLE_QUESTIONS = [
  "How does Reciprocal Rank Fusion combine BM25 and dense rankings?",
  "Why do Transformers divide QK^T by sqrt(d_k)?",
  "What PSI threshold signals significant data drift?",
  "How does Grouped-Query Attention improve LLM serving?",
];

export default function StudioPage() {
  const { user } = useAuth();
  const [overview, setOverview] = useState<Overview | null>(null);
  const [history, setHistory] = useState<QueryHistoryItem[]>([]);
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<RetrievalMode>("hybrid_rerank");
  const [topK, setTopK] = useState(4);
  const [alpha, setAlpha] = useState(0.5);
  const [selectedDocs, setSelectedDocs] = useState<number[]>([]);
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [activeCite, setActiveCite] = useState<number | null>(null);

  const loadMeta = useCallback(async () => {
    const [ov, hist] = await Promise.all([api.getOverview(), api.getHistory()]);
    setOverview(ov);
    setHistory(hist);
  }, []);

  useEffect(() => {
    if (user) loadMeta().catch(() => {});
  }, [user, loadMeta]);

  const executeQuery = async (q: string) => {
    if (!q.trim()) return;
    setRunning(true);
    setQuestion(q);
    try {
      const res = await api.query({
        question: q.trim(),
        mode,
        top_k: topK,
        rrf_alpha: alpha,
        doc_ids: selectedDocs.length ? selectedDocs : undefined,
      });
      setResult(res);
      setActiveCite(res.citations[0]?.rank ?? null);
      await loadMeta();
    } finally {
      setRunning(false);
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    executeQuery(question);
  };

  const toggleDoc = (id: number) => {
    setSelectedDocs((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  return (
    <AppShell>
      <div className="space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
          <div>
            <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight flex items-center gap-2.5">
              <Sparkles className="h-6 w-6 text-violet-400" />
              Hybrid RAG Q&amp;A Studio
            </h1>
            <p className="text-sm mt-1" style={{ color: "var(--muted)" }}>
              Compare retrieval pipelines live with score decomposition, faithfulness metrics, and exact page citations.
            </p>
          </div>
          {overview && (
            <div className="flex flex-wrap gap-2 text-[11px]">
              <span className="card-subtle px-2.5 py-1 font-mono">
                Embed: <strong>{overview.embedding_backend}</strong>
              </span>
              <span className="card-subtle px-2.5 py-1 font-mono">
                Gen: <strong>{overview.generator_engine}</strong>
              </span>
              <span className="card-subtle px-2.5 py-1 tabular-nums">
                {overview.documents_count} docs · {overview.chunks_count} chunks
              </span>
            </div>
          )}
        </div>

        {/* Query Controls Card */}
        <div className="card p-5 space-y-4">
          <form onSubmit={handleSubmit} className="flex flex-col sm:flex-row gap-2.5">
            <div className="relative flex-1">
              <Search className="h-4 w-4 absolute left-3.5 top-1/2 -translate-y-1/2" style={{ color: "var(--muted)" }} />
              <input
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Ask a grounded question across your uploaded documents..."
                className="input-field w-full pl-10 pr-4 py-3 text-sm"
              />
            </div>
            <button type="submit" disabled={running || !question.trim()} className="btn-primary px-6 py-3 text-sm cursor-pointer shrink-0">
              {running ? "Retrieving..." : "Ask & Cite"}
            </button>
          </form>

          {/* Sample Queries */}
          <div className="flex gap-2 overflow-x-auto pb-1">
            {SAMPLE_QUESTIONS.map((sq) => (
              <button
                key={sq}
                onClick={() => executeQuery(sq)}
                className="px-3 py-1 rounded-full text-[11px] whitespace-nowrap cursor-pointer"
                style={{ background: "var(--surface-2)", border: "1px solid var(--border)", color: "var(--text-secondary)" }}
              >
                {sq}
              </button>
            ))}
          </div>

          {/* Pipeline Tuning Bar */}
          <div className="grid lg:grid-cols-12 gap-4 pt-2 border-t items-center" style={{ borderColor: "var(--border)" }}>
            <div className="lg:col-span-6 grid grid-cols-2 sm:grid-cols-4 gap-1.5">
              {MODES.map((m) => {
                const active = mode === m.id;
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setMode(m.id)}
                    className="p-2 rounded-xl border text-left cursor-pointer transition-colors"
                    style={{
                      background: active ? "var(--accent-soft)" : "var(--surface-2)",
                      borderColor: active ? "var(--accent)" : "var(--border)",
                    }}
                  >
                    <p className="text-[11px] font-semibold" style={{ color: active ? "var(--accent-hover)" : "var(--text)" }}>{m.label}</p>
                    <p className="text-[10px]" style={{ color: "var(--muted)" }}>{m.desc}</p>
                  </button>
                );
              })}
            </div>

            <div className="lg:col-span-3 flex items-center gap-2 text-xs">
              <SlidersHorizontal className="h-3.5 w-3.5 shrink-0" style={{ color: "var(--muted)" }} />
              <span className="shrink-0" style={{ color: "var(--muted)" }}>RRF α</span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.1}
                value={alpha}
                onChange={(e) => setAlpha(Number(e.target.value))}
                className="w-full accent-violet-500"
              />
              <span className="font-mono w-8 text-right">{alpha.toFixed(1)}</span>
            </div>

            <div className="lg:col-span-3 flex items-center justify-end gap-2 text-xs">
              <span style={{ color: "var(--muted)" }}>Top-K</span>
              <select value={topK} onChange={(e) => setTopK(Number(e.target.value))} className="input-field px-2.5 py-1.5 text-xs tabular-nums">
                {[2, 3, 4, 6, 8].map((k) => (
                  <option key={k} value={k}>{k} chunks</option>
                ))}
              </select>
            </div>
          </div>

          {/* Document Filter Chips */}
          {overview && overview.documents.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
              <span style={{ color: "var(--muted)" }} className="mr-1">Scope:</span>
              <button
                onClick={() => setSelectedDocs([])}
                className="px-2.5 py-1 rounded-full cursor-pointer"
                style={{
                  background: selectedDocs.length === 0 ? "var(--accent-soft)" : "var(--surface-2)",
                  color: selectedDocs.length === 0 ? "var(--accent-hover)" : "var(--muted)",
                  border: "1px solid var(--border)",
                }}
              >
                All docs
              </button>
              {overview.documents.map((d) => {
                const active = selectedDocs.includes(d.id);
                return (
                  <button
                    key={d.id}
                    onClick={() => toggleDoc(d.id)}
                    className="px-2.5 py-1 rounded-full cursor-pointer"
                    style={{
                      background: active ? "var(--cyan-soft)" : "var(--surface-2)",
                      color: active ? "var(--cyan)" : "var(--muted)",
                      border: "1px solid var(--border)",
                    }}
                  >
                    {d.title}
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Result + Citations */}
        <div className="grid lg:grid-cols-12 gap-5">
          <div className="lg:col-span-8 space-y-5">
            {result ? (
              <>
                <div className="card p-6 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b" style={{ borderColor: "var(--border)" }}>
                    <span className="text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--accent-hover)" }}>
                      Grounded Answer ({result.mode})
                    </span>
                    <div className="flex items-center gap-3 text-[11px] tabular-nums">
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full" style={{ background: "var(--emerald-soft)", color: "var(--emerald)" }}>
                        <ShieldCheck className="h-3 w-3" />
                        Faithfulness {Math.round(result.faithfulness_score * 100)}%
                      </span>
                      <span className="inline-flex items-center gap-1" style={{ color: "var(--muted)" }}>
                        <Clock className="h-3 w-3" />
                        {result.latency_ms} ms
                      </span>
                    </div>
                  </div>
                  <p className="text-sm leading-relaxed whitespace-pre-wrap">{result.answer}</p>
                  <div className="flex flex-wrap gap-1.5 pt-1">
                    {result.citations.map((c) => (
                      <button
                        key={c.chunk_id}
                        onClick={() => setActiveCite(c.rank)}
                        className="px-2.5 py-1 rounded-full text-[11px] font-medium cursor-pointer"
                        style={{
                          background: activeCite === c.rank ? "var(--accent)" : "var(--surface-2)",
                          color: activeCite === c.rank ? "#fff" : "var(--text-secondary)",
                        }}
                      >
                        [{c.rank}] {c.doc_title} · p.{c.page_number}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Retrieved Citations & Score Decomposition */}
                <div className="space-y-3">
                  <h2 className="font-semibold text-sm">Retrieved Passages &amp; Score Decomposition</h2>
                  {result.citations.map((c) => (
                    <div
                      key={c.chunk_id}
                      onClick={() => setActiveCite(c.rank)}
                      className="card p-4 space-y-2.5 cursor-pointer transition-colors"
                      style={{ borderColor: activeCite === c.rank ? "var(--accent)" : "var(--border)" }}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                        <span className="font-semibold flex items-center gap-1.5">
                          <span className="px-1.5 py-0.5 rounded font-mono text-[10px]" style={{ background: "var(--accent-soft)", color: "var(--accent-hover)" }}>
                            [{c.rank}]
                          </span>
                          <FileText className="h-3.5 w-3.5 text-cyan-400" />
                          {c.doc_title}
                          <span style={{ color: "var(--muted)" }}>· p.{c.page_number} (chunk #{c.chunk_index})</span>
                        </span>
                        <div className="flex flex-wrap gap-2 text-[10px] font-mono tabular-nums">
                          <span className="px-1.5 py-0.5 rounded" style={{ background: "var(--surface-2)" }}>Dense {c.dense_score.toFixed(3)}</span>
                          <span className="px-1.5 py-0.5 rounded" style={{ background: "var(--surface-2)" }}>BM25 {c.bm25_score.toFixed(3)}</span>
                          <span className="px-1.5 py-0.5 rounded" style={{ background: "var(--surface-2)" }}>RRF {c.rrf_score.toFixed(4)}</span>
                          {c.rerank_score > 0 && (
                            <span className="px-1.5 py-0.5 rounded" style={{ background: "var(--emerald-soft)", color: "var(--emerald)" }}>
                              Rerank {c.rerank_score.toFixed(3)}
                            </span>
                          )}
                        </div>
                      </div>
                      <p className="text-xs leading-relaxed" style={{ color: "var(--text-secondary)" }}>
                        {c.content}
                      </p>
                    </div>
                  ))}
                </div>
              </>
            ) : (
              <div className="card p-12 text-center space-y-2">
                <Sparkles className="h-8 w-8 mx-auto text-violet-400" />
                <p className="text-sm font-medium">Run a query to inspect dual-retrieval scores &amp; citations</p>
                <p className="text-xs" style={{ color: "var(--muted)" }}>
                  Click any sample question above or switch between BM25, Dense, Hybrid RRF, and Rerank modes.
                </p>
              </div>
            )}
          </div>

          {/* Query History Sidebar */}
          <div className="lg:col-span-4 card p-5 space-y-3 self-start">
            <div className="flex items-center justify-between">
              <h2 className="font-semibold text-sm">Recent Queries</h2>
              <button
                onClick={async () => { await api.clearHistory(); setHistory([]); }}
                disabled={history.length === 0}
                className="p-1 rounded hover:text-rose-400 cursor-pointer"
                style={{ color: "var(--muted)" }}
                title="Clear history"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
            <div className="space-y-2 max-h-[480px] overflow-y-auto pr-1">
              {history.length === 0 ? (
                <p className="text-xs py-6 text-center" style={{ color: "var(--muted)" }}>No queries yet.</p>
              ) : (
                history.map((h) => (
                  <button
                    key={h.id}
                    onClick={() => executeQuery(h.question)}
                    className="w-full text-left card-subtle p-3 space-y-1 cursor-pointer hover:border-violet-500/40 transition-colors"
                  >
                    <p className="text-xs font-medium line-clamp-2">{h.question}</p>
                    <div className="flex items-center justify-between text-[10px] font-mono" style={{ color: "var(--muted)" }}>
                      <span>{h.mode}</span>
                      <span>{Math.round(h.faithfulness * 100)}% · {h.latency_ms}ms</span>
                    </div>
                  </button>
                ))
              )}
            </div>
          </div>
        </div>
      </div>
    </AppShell>
  );
}

"use client";

import { FormEvent, useCallback, useEffect, useState } from "react";
import { CheckCircle2, FlaskConical, Play, Plus, Trash2, XCircle } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { AppShell } from "@/components/AppShell";
import { api } from "@/lib/api";
import { useAuth } from "@/lib/providers";
import type { EvalCase, EvalRun } from "@/lib/types";

export default function EvalPage() {
  const { user } = useAuth();
  const [cases, setCases] = useState<EvalCase[]>([]);
  const [runs, setRuns] = useState<EvalRun[]>([]);
  const [topK, setTopK] = useState(4);
  const [alpha, setAlpha] = useState(0.5);
  const [running, setRunning] = useState(false);

  // New eval case form
  const [question, setQuestion] = useState("");
  const [expectedDoc, setExpectedDoc] = useState("");
  const [keywords, setKeywords] = useState("");

  const load = useCallback(async () => {
    const [c, r] = await Promise.all([api.listEvalCases(), api.listEvalRuns()]);
    setCases(c);
    setRuns(r);
  }, []);

  useEffect(() => {
    if (user) load().catch(() => {});
  }, [user, load]);

  const handleRun = async () => {
    setRunning(true);
    try {
      const run = await api.runEval(topK, alpha);
      setRuns((prev) => [run, ...prev]);
    } finally {
      setRunning(false);
    }
  };

  const handleAddCase = async (e: FormEvent) => {
    e.preventDefault();
    if (!question.trim() || !expectedDoc.trim()) return;
    const created = await api.createEvalCase({
      question,
      expected_doc_title: expectedDoc,
      expected_keywords: keywords,
    });
    setCases((prev) => [created, ...prev]);
    setQuestion("");
    setExpectedDoc("");
    setKeywords("");
  };

  const handleDeleteCase = async (id: number) => {
    await api.deleteEvalCase(id);
    setCases((prev) => prev.filter((c) => c.id !== id));
  };

  const latest = runs[0] || null;
  const chartData = (latest?.results || []).map((m) => ({
    name: m.label,
    "Hit@K %": Math.round(m.hit_rate_at_k * 100),
    "MRR %": Math.round(m.mrr * 100),
    "Precision %": Math.round(m.context_precision * 100),
    "Faithfulness %": Math.round(m.avg_faithfulness * 100),
  }));

  return (
    <AppShell>
      <div className="space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
          <div>
            <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight flex items-center gap-2.5">
              <FlaskConical className="h-6 w-6 text-emerald-400" />
              RAG Evaluation Benchmarks
            </h1>
            <p className="text-sm mt-1" style={{ color: "var(--muted)" }}>
              Measure BM25 vs. Dense FAISS vs. Hybrid RRF vs. Hybrid + Rerank side-by-side on your golden dataset.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2.5">
            <select value={topK} onChange={(e) => setTopK(Number(e.target.value))} className="input-field px-3 py-2 text-xs">
              {[2, 3, 4, 5].map((k) => <option key={k} value={k}>Top-{k}</option>)}
            </select>
            <input
              type="number"
              min={0}
              max={1}
              step={0.1}
              value={alpha}
              onChange={(e) => setAlpha(Number(e.target.value))}
              className="input-field w-20 px-2.5 py-2 text-xs font-mono"
              title="RRF alpha (dense weight)"
            />
            <button onClick={handleRun} disabled={running || cases.length === 0} className="btn-primary px-4 py-2 text-xs inline-flex items-center gap-1.5 cursor-pointer">
              <Play className="h-3.5 w-3.5" />
              {running ? "Benchmarking..." : "Run 4-Mode Benchmark"}
            </button>
          </div>
        </div>

        {latest ? (
          <>
            <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
              {latest.results.map((m) => (
                <div key={m.mode} className="card p-4 space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <p className="text-xs font-semibold">{m.label}</p>
                    <span className="text-[10px] font-mono" style={{ color: "var(--muted)" }}>{m.avg_latency_ms}ms</span>
                  </div>
                  <p className="text-2xl font-semibold tabular-nums">{Math.round(m.hit_rate_at_k * 100)}%</p>
                  <p className="text-[11px] tabular-nums" style={{ color: "var(--muted)" }}>
                    Hit@{latest.top_k} · MRR {(m.mrr * 100).toFixed(1)}% · Prec {(m.context_precision * 100).toFixed(1)}%
                  </p>
                </div>
              ))}
            </div>

            <div className="card p-5 sm:p-6 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="font-semibold text-sm">Side-by-Side Retrieval Quality Comparison</h2>
                <span className="text-[11px] font-mono" style={{ color: "var(--muted)" }}>
                  {latest.num_cases} eval cases · backend: {latest.embedding_backend}
                </span>
              </div>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="var(--border)" />
                    <XAxis dataKey="name" tick={{ fill: "var(--text-secondary)", fontSize: 11 }} axisLine={false} tickLine={false} />
                    <YAxis domain={[0, 100]} tick={{ fill: "var(--muted)", fontSize: 11 }} axisLine={false} tickLine={false} />
                    <Tooltip contentStyle={{ background: "var(--surface)", border: "1px solid var(--border-strong)", borderRadius: 10, fontSize: 12, color: "var(--text)" }} />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="Hit@K %" fill="#8b5cf6" radius={[5, 5, 0, 0]} />
                    <Bar dataKey="MRR %" fill="#22d3ee" radius={[5, 5, 0, 0]} />
                    <Bar dataKey="Precision %" fill="#10b981" radius={[5, 5, 0, 0]} />
                    <Bar dataKey="Faithfulness %" fill="#f59e0b" radius={[5, 5, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Per-case table for Hybrid + Rerank */}
            <div className="card overflow-hidden">
              <div className="px-5 py-3.5 border-b" style={{ borderColor: "var(--border)" }}>
                <h2 className="font-semibold text-sm">Per-Case Results (Hybrid RRF + Rerank)</h2>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr style={{ background: "var(--surface-2)", color: "var(--muted)" }}>
                      <th className="py-2.5 px-4 font-medium">Question</th>
                      <th className="py-2.5 px-4 font-medium">Expected Doc</th>
                      <th className="py-2.5 px-4 font-medium">Hit</th>
                      <th className="py-2.5 px-4 font-medium">Rank</th>
                      <th className="py-2.5 px-4 font-medium">Precision</th>
                      <th className="py-2.5 px-4 font-medium">Latency</th>
                    </tr>
                  </thead>
                  <tbody>
                    {latest.results[latest.results.length - 1]?.per_case.map((pc, idx) => (
                      <tr key={idx} className="border-t" style={{ borderColor: "var(--border)" }}>
                        <td className="py-2.5 px-4">{pc.question}</td>
                        <td className="py-2.5 px-4 font-mono text-[11px]" style={{ color: "var(--muted)" }}>{pc.expected_doc}</td>
                        <td className="py-2.5 px-4">
                          {pc.hit ? <CheckCircle2 className="h-4 w-4 text-emerald-400" /> : <XCircle className="h-4 w-4 text-rose-400" />}
                        </td>
                        <td className="py-2.5 px-4 font-mono">{pc.first_hit_rank ?? "—"}</td>
                        <td className="py-2.5 px-4 tabular-nums">{Math.round(pc.precision * 100)}%</td>
                        <td className="py-2.5 px-4 font-mono">{pc.latency_ms}ms</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        ) : (
          <div className="card p-10 text-center space-y-2">
            <FlaskConical className="h-8 w-8 mx-auto text-emerald-400" />
            <p className="text-sm font-medium">No benchmark run yet</p>
            <p className="text-xs" style={{ color: "var(--muted)" }}>Click <strong>Run 4-Mode Benchmark</strong> above to compare all 4 retrieval engines.</p>
          </div>
        )}

        {/* Golden Dataset Manager */}
        <div className="card p-5 space-y-4">
          <h2 className="font-semibold text-sm">Golden Evaluation Dataset ({cases.length} cases)</h2>
          <form onSubmit={handleAddCase} className="grid sm:grid-cols-12 gap-2.5">
            <input required value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="Evaluation question..." className="input-field sm:col-span-5 px-3 py-2 text-xs" />
            <input required value={expectedDoc} onChange={(e) => setExpectedDoc(e.target.value)} placeholder="Expected document title" className="input-field sm:col-span-3 px-3 py-2 text-xs" />
            <input value={keywords} onChange={(e) => setKeywords(e.target.value)} placeholder="Keywords (comma-sep)" className="input-field sm:col-span-3 px-3 py-2 text-xs" />
            <button type="submit" className="btn-primary sm:col-span-1 py-2 text-xs inline-flex items-center justify-center gap-1 cursor-pointer">
              <Plus className="h-3.5 w-3.5" /> Add
            </button>
          </form>
          <div className="space-y-2">
            {cases.map((c) => (
              <div key={c.id} className="card-subtle px-3.5 py-2.5 flex items-center justify-between gap-3 text-xs">
                <div className="min-w-0">
                  <p className="font-medium truncate">{c.question}</p>
                  <p className="text-[11px] font-mono truncate" style={{ color: "var(--muted)" }}>
                    Doc: {c.expected_doc_title} {c.expected_keywords ? `· kw: ${c.expected_keywords}` : ""}
                  </p>
                </div>
                <button onClick={() => handleDeleteCase(c.id)} className="p-1 rounded hover:text-rose-400 cursor-pointer shrink-0" style={{ color: "var(--muted)" }}>
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
          </div>
        </div>
      </div>
    </AppShell>
  );
}

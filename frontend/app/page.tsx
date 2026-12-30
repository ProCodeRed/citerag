"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { ArrowRight, FileText, FlaskConical, Layers, SearchCheck } from "lucide-react";
import { useAuth } from "@/lib/providers";

export default function LandingPage() {
  const router = useRouter();
  const { user, loading, login } = useAuth();
  const [demoLoading, setDemoLoading] = useState(false);

  useEffect(() => {
    if (!loading && user) router.replace("/studio");
  }, [loading, user, router]);

  const handleDemo = async () => {
    setDemoLoading(true);
    try {
      await login("demo@citerag.ai", "CiteRAG123!");
      router.push("/studio");
    } catch {
      router.push("/login");
    } finally {
      setDemoLoading(false);
    }
  };

  return (
    <div className="min-h-screen flex flex-col">
      <header className="border-b sticky top-0 z-20 backdrop-blur-md" style={{ background: "color-mix(in srgb, var(--bg) 82%, transparent)", borderColor: "var(--border)" }}>
        <div className="max-w-6xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between">
          <Link href="/" className="flex items-center gap-2.5 font-semibold tracking-tight">
            <span className="h-8 w-8 rounded-lg bg-gradient-to-br from-violet-500 to-cyan-500 flex items-center justify-center text-white">
              <SearchCheck className="h-4 w-4" />
            </span>
            <span>CiteRAG</span>
          </Link>
          <div className="flex items-center gap-2.5">
            <Link href="/login" className="btn-ghost px-3.5 py-1.5 text-sm">Sign in</Link>
            <Link href="/register" className="btn-primary px-3.5 py-1.5 text-sm">Get started</Link>
          </div>
        </div>
      </header>

      <main className="flex-1">
        <section className="max-w-6xl mx-auto px-4 sm:px-6 pt-16 pb-20 sm:pt-24 sm:pb-24">
          <div className="grid lg:grid-cols-12 gap-12 items-center">
            <div className="lg:col-span-7 space-y-6">
              <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-medium border" style={{ background: "var(--accent-soft)", borderColor: "color-mix(in srgb, var(--accent) 30%, transparent)", color: "var(--accent-hover)" }}>
                <Layers className="h-3.5 w-3.5" />
                Core AI/ML Showcase · FAISS + BM25 + RRF + ONNX Embeddings
              </div>
              <h1 className="text-4xl sm:text-5xl lg:text-[3.4rem] font-semibold tracking-tight leading-[1.08]">
                Hybrid RAG engine with{" "}
                <span className="bg-gradient-to-r from-violet-400 via-fuchsia-400 to-cyan-400 bg-clip-text text-transparent">
                  exact citations &amp; eval benchmarks
                </span>
              </h1>
              <p className="text-base sm:text-lg max-w-xl leading-relaxed" style={{ color: "var(--muted)" }}>
                Upload PDFs, Markdown, or source code. CiteRAG fuses local ONNX vector embeddings (FAISS) with BM25 lexical search via Reciprocal Rank Fusion, reranks passages, cites exact pages, and benchmarks all 4 retrieval modes on Hit@K, MRR, and faithfulness.
              </p>
              <div className="flex flex-wrap items-center gap-3 pt-1">
                <button onClick={handleDemo} disabled={demoLoading} className="btn-primary px-5 py-3 text-sm inline-flex items-center gap-2 cursor-pointer">
                  {demoLoading ? "Launching lab..." : "Try Live Demo"}
                  <ArrowRight className="h-4 w-4" />
                </button>
                <Link href="/register" className="btn-ghost px-5 py-3 text-sm">Create account</Link>
              </div>
            </div>

            <div className="lg:col-span-5">
              <div className="card p-6 space-y-4">
                <p className="text-xs uppercase tracking-wider font-medium" style={{ color: "var(--muted)" }}>Retrieval Pipeline</p>
                {[
                  { step: "01", title: "Parse & Chunk", desc: "PDF page numbers + recursive / sentence overlap splitting", color: "#8b5cf6" },
                  { step: "02", title: "Dual Retrieval", desc: "BM25Okapi sparse + FAISS BGE-small ONNX cosine vectors", color: "#22d3ee" },
                  { step: "03", title: "RRF + Rerank", desc: "Reciprocal Rank Fusion (α tunable) + bigram & coverage reranker", color: "#10b981" },
                  { step: "04", title: "Cite & Evaluate", desc: "Inline [1][2] page citations + Hit@K, MRR & faithfulness eval", color: "#f59e0b" },
                ].map((s) => (
                  <div key={s.step} className="card-subtle p-3.5 flex items-start gap-3">
                    <span className="font-mono text-xs font-bold px-2 py-1 rounded-md shrink-0" style={{ background: `${s.color}22`, color: s.color }}>{s.step}</span>
                    <div>
                      <p className="text-sm font-semibold">{s.title}</p>
                      <p className="text-xs mt-0.5" style={{ color: "var(--muted)" }}>{s.desc}</p>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>

        <section className="border-t py-16" style={{ borderColor: "var(--border)", background: "var(--surface)" }}>
          <div className="max-w-6xl mx-auto px-4 sm:px-6 grid sm:grid-cols-3 gap-5">
            {[
              { icon: SearchCheck, title: "Score Decomposition", desc: "Inspect exact Dense, BM25, RRF, and Rerank scores on every retrieved passage.", color: "#8b5cf6" },
              { icon: FileText, title: "Chunk Inspector", desc: "Compare recursive vs. sentence chunking sizes and overlaps with exact page provenance.", color: "#22d3ee" },
              { icon: FlaskConical, title: "4-Mode Benchmark Lab", desc: "Run BM25 vs. Dense vs. Hybrid vs. Hybrid+Rerank side-by-side on golden eval questions.", color: "#10b981" },
            ].map(({ icon: Icon, title, desc, color }) => (
              <div key={title} className="card-subtle p-5 space-y-2.5">
                <div className="h-9 w-9 rounded-lg flex items-center justify-center" style={{ background: `${color}22`, color }}><Icon className="h-4.5 w-4.5" /></div>
                <h3 className="font-semibold text-sm">{title}</h3>
                <p className="text-xs leading-relaxed" style={{ color: "var(--muted)" }}>{desc}</p>
              </div>
            ))}
          </div>
        </section>
      </main>
    </div>
  );
}

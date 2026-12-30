"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { FormEvent, useState } from "react";
import { ArrowRight, SearchCheck, Sparkles } from "lucide-react";
import { useAuth } from "@/lib/providers";

export default function LoginPage() {
  const router = useRouter();
  const { login } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try { await login(email, password); router.push("/studio"); }
    catch (err) { setError(err instanceof Error ? err.message : "Sign in failed."); }
    finally { setSubmitting(false); }
  };

  const handleDemo = async () => {
    setError(null);
    setSubmitting(true);
    try { await login("demo@citerag.ai", "CiteRAG123!"); router.push("/studio"); }
    catch (err) { setError(err instanceof Error ? err.message : "Demo unavailable."); }
    finally { setSubmitting(false); }
  };

  return (
    <div className="min-h-screen flex items-center justify-center p-4">
      <div className="w-full max-w-md space-y-6">
        <div className="flex flex-col items-center text-center gap-2">
          <Link href="/" className="h-11 w-11 rounded-2xl bg-gradient-to-br from-violet-500 to-cyan-500 flex items-center justify-center text-white">
            <SearchCheck className="h-5 w-5" />
          </Link>
          <h1 className="text-2xl font-semibold mt-2">Sign in to CiteRAG</h1>
          <p className="text-sm" style={{ color: "var(--muted)" }}>Explore local Hybrid RAG retrieval &amp; benchmarks</p>
        </div>
        <div className="card p-6 space-y-5">
          <button type="button" onClick={handleDemo} disabled={submitting} className="w-full py-2.5 px-4 rounded-xl text-sm font-medium flex items-center justify-center gap-2 cursor-pointer" style={{ background: "var(--accent-soft)", color: "var(--accent-hover)", border: "1px solid color-mix(in srgb, var(--accent) 30%, transparent)" }}>
            <Sparkles className="h-4 w-4" /> Try Demo Account (Arjun Mehta)
          </button>
          {error && <div className="px-3.5 py-2.5 rounded-lg text-xs" style={{ background: "var(--rose-soft)", color: "var(--rose)" }}>{error}</div>}
          <form onSubmit={handleSubmit} className="space-y-4">
            <input type="email" required value={email} onChange={(e) => setEmail(e.target.value)} placeholder="Email" className="input-field w-full px-3.5 py-2.5 text-sm" />
            <input type="password" required value={password} onChange={(e) => setPassword(e.target.value)} placeholder="Password" className="input-field w-full px-3.5 py-2.5 text-sm" />
            <button type="submit" disabled={submitting} className="btn-primary w-full py-2.5 text-sm inline-flex items-center justify-center gap-2 cursor-pointer">
              {submitting ? "Signing in..." : "Sign in"} <ArrowRight className="h-4 w-4" />
            </button>
          </form>
          <p className="text-center text-xs" style={{ color: "var(--muted)" }}>Demo: <span className="font-mono">demo@citerag.ai</span> / <span className="font-mono">CiteRAG123!</span></p>
        </div>
        <p className="text-center text-sm" style={{ color: "var(--muted)" }}>New? <Link href="/register" className="font-medium hover:underline" style={{ color: "var(--accent-hover)" }}>Create account</Link></p>
      </div>
    </div>
  );
}

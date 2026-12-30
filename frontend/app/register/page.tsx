"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { FormEvent, useState } from "react";
import { ArrowRight, SearchCheck } from "lucide-react";
import { useAuth } from "@/lib/providers";

export default function RegisterPage() {
  const router = useRouter();
  const { register } = useAuth();
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try { await register(email, fullName, password); router.push("/studio"); }
    catch (err) { setError(err instanceof Error ? err.message : "Registration failed."); }
    finally { setSubmitting(false); }
  };

  return (
    <div className="min-h-screen flex items-center justify-center p-4">
      <div className="w-full max-w-md space-y-6">
        <div className="flex flex-col items-center text-center gap-2">
          <Link href="/" className="h-11 w-11 rounded-2xl bg-gradient-to-br from-violet-500 to-cyan-500 flex items-center justify-center text-white">
            <SearchCheck className="h-5 w-5" />
          </Link>
          <h1 className="text-2xl font-semibold mt-2">Create account</h1>
        </div>
        <div className="card p-6 space-y-4">
          {error && <div className="px-3.5 py-2.5 rounded-lg text-xs" style={{ background: "var(--rose-soft)", color: "var(--rose)" }}>{error}</div>}
          <form onSubmit={handleSubmit} className="space-y-4">
            <input required minLength={2} value={fullName} onChange={(e) => setFullName(e.target.value)} placeholder="Full name" className="input-field w-full px-3.5 py-2.5 text-sm" />
            <input type="email" required value={email} onChange={(e) => setEmail(e.target.value)} placeholder="Email" className="input-field w-full px-3.5 py-2.5 text-sm" />
            <input type="password" required minLength={6} value={password} onChange={(e) => setPassword(e.target.value)} placeholder="Password (6+ chars)" className="input-field w-full px-3.5 py-2.5 text-sm" />
            <button type="submit" disabled={submitting} className="btn-primary w-full py-2.5 text-sm inline-flex items-center justify-center gap-2 cursor-pointer">
              {submitting ? "Creating..." : "Create account"} <ArrowRight className="h-4 w-4" />
            </button>
          </form>
        </div>
        <p className="text-center text-sm" style={{ color: "var(--muted)" }}>Already have an account? <Link href="/login" className="font-medium hover:underline" style={{ color: "var(--accent-hover)" }}>Sign in</Link></p>
      </div>
    </div>
  );
}

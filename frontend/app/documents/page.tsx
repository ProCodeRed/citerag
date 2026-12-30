"use client";

import { FormEvent, useCallback, useEffect, useState } from "react";
import { FileText, Layers, Trash2, Upload } from "lucide-react";
import { AppShell } from "@/components/AppShell";
import { api } from "@/lib/api";
import { useAuth } from "@/lib/providers";
import type { ChunkItem, RagDocument } from "@/lib/types";

export default function DocumentsPage() {
  const { user } = useAuth();
  const [docs, setDocs] = useState<RagDocument[]>([]);
  const [selectedDoc, setSelectedDoc] = useState<RagDocument | null>(null);
  const [chunks, setChunks] = useState<ChunkItem[]>([]);

  // Upload form
  const [title, setTitle] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [strategy, setStrategy] = useState<"recursive" | "sentence">("recursive");
  const [chunkSize, setChunkSize] = useState(520);
  const [chunkOverlap, setChunkOverlap] = useState(80);
  const [uploading, setUploading] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadDocs = useCallback(async () => {
    const list = await api.listDocuments();
    setDocs(list);
    if (list.length > 0 && !selectedDoc) {
      setSelectedDoc(list[0]);
      const ch = await api.listChunks(list[0].id);
      setChunks(ch);
    }
  }, [selectedDoc]);

  useEffect(() => {
    if (user) loadDocs().catch(() => {});
  }, [user]); // eslint-disable-line react-hooks/exhaustive-deps

  const inspectDoc = async (doc: RagDocument) => {
    setSelectedDoc(doc);
    const ch = await api.listChunks(doc.id);
    setChunks(ch);
  };

  const handleUpload = async (e: FormEvent) => {
    e.preventDefault();
    if (!file) { setError("Choose a PDF, Markdown, TXT, or code file."); return; }
    setUploading(true);
    setError(null);
    setMessage(null);
    try {
      const fd = new FormData();
      fd.append("title", title);
      fd.append("strategy", strategy);
      fd.append("chunk_size", String(chunkSize));
      fd.append("chunk_overlap", String(chunkOverlap));
      fd.append("file", file);
      const created = await api.uploadDocument(fd);
      setMessage(`Indexed "${created.title}" into ${created.chunk_count} chunks across ${created.page_count} page(s).`);
      setTitle("");
      setFile(null);
      const list = await api.listDocuments();
      setDocs(list);
      await inspectDoc(created);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (docId: number) => {
    await api.deleteDocument(docId);
    const remaining = docs.filter((d) => d.id !== docId);
    setDocs(remaining);
    if (selectedDoc?.id === docId) {
      if (remaining[0]) await inspectDoc(remaining[0]);
      else { setSelectedDoc(null); setChunks([]); }
    }
  };

  return (
    <AppShell>
      <div className="space-y-6">
        <div>
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight flex items-center gap-2.5">
            <FileText className="h-6 w-6 text-cyan-400" />
            Knowledge Base &amp; Chunk Inspector
          </h1>
          <p className="text-sm mt-1" style={{ color: "var(--muted)" }}>
            Upload PDFs, Markdown, TXT, or code files and tune chunking strategy, size, and overlap.
          </p>
        </div>

        {message && <div className="card px-4 py-3 text-xs font-medium" style={{ background: "var(--emerald-soft)", color: "var(--emerald)" }}>{message}</div>}
        {error && <div className="card px-4 py-3 text-xs" style={{ background: "var(--rose-soft)", color: "var(--rose)" }}>{error}</div>}

        <form onSubmit={handleUpload} className="card p-5 grid sm:grid-cols-2 lg:grid-cols-6 gap-3 items-end">
          <div className="space-y-1 lg:col-span-2">
            <label className="text-[11px]" style={{ color: "var(--muted)" }}>File (PDF / MD / TXT / PY / TS)</label>
            <input
              type="file"
              accept=".pdf,.md,.txt,.py,.ts,.tsx,.js"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
              className="input-field w-full px-3 py-2 text-xs file:mr-2 file:rounded file:border-0 file:bg-violet-500/20 file:px-2 file:py-0.5 file:text-xs file:text-violet-300"
            />
          </div>
          <div className="space-y-1">
            <label className="text-[11px]" style={{ color: "var(--muted)" }}>Title (optional)</label>
            <input value={title} onChange={(e) => setTitle(e.target.value)} placeholder="Auto from filename" className="input-field w-full px-3 py-2 text-xs" />
          </div>
          <div className="space-y-1">
            <label className="text-[11px]" style={{ color: "var(--muted)" }}>Strategy</label>
            <select value={strategy} onChange={(e) => setStrategy(e.target.value as "recursive" | "sentence")} className="input-field w-full px-3 py-2 text-xs">
              <option value="recursive">Recursive</option>
              <option value="sentence">Sentence</option>
            </select>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <div className="space-y-1">
              <label className="text-[11px]" style={{ color: "var(--muted)" }}>Size</label>
              <input type="number" min={180} max={2000} value={chunkSize} onChange={(e) => setChunkSize(Number(e.target.value))} className="input-field w-full px-2 py-2 text-xs tabular-nums" />
            </div>
            <div className="space-y-1">
              <label className="text-[11px]" style={{ color: "var(--muted)" }}>Overlap</label>
              <input type="number" min={0} max={400} value={chunkOverlap} onChange={(e) => setChunkOverlap(Number(e.target.value))} className="input-field w-full px-2 py-2 text-xs tabular-nums" />
            </div>
          </div>
          <button type="submit" disabled={uploading} className="btn-primary py-2.5 px-4 text-xs inline-flex items-center justify-center gap-1.5 cursor-pointer">
            <Upload className="h-3.5 w-3.5" />
            {uploading ? "Indexing..." : "Ingest"}
          </button>
        </form>

        <div className="grid lg:grid-cols-12 gap-5">
          <div className="lg:col-span-5 card p-4 space-y-2.5 self-start">
            <h2 className="font-semibold text-sm px-1">Indexed Documents ({docs.length})</h2>
            {docs.map((d) => {
              const active = selectedDoc?.id === d.id;
              return (
                <div
                  key={d.id}
                  onClick={() => inspectDoc(d)}
                  className="p-3.5 rounded-xl border cursor-pointer transition-colors"
                  style={{
                    background: active ? "var(--accent-soft)" : "var(--surface-2)",
                    borderColor: active ? "var(--accent)" : "var(--border)",
                  }}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <p className="text-xs font-semibold truncate">{d.title}</p>
                      <p className="text-[11px] mt-0.5 font-mono" style={{ color: "var(--muted)" }}>
                        {d.doc_type.toUpperCase()} · {d.page_count}p · {d.chunk_count} chunks · {d.strategy}
                      </p>
                    </div>
                    <button
                      onClick={(e) => { e.stopPropagation(); handleDelete(d.id); }}
                      className="p-1 rounded hover:text-rose-400 cursor-pointer"
                      style={{ color: "var(--muted)" }}
                      title="Delete document"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>

          <div className="lg:col-span-7 card p-5 space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="font-semibold text-sm flex items-center gap-2">
                <Layers className="h-4 w-4 text-violet-400" />
                {selectedDoc ? `Chunks — ${selectedDoc.title}` : "Select a document"}
              </h2>
              {selectedDoc && (
                <span className="text-[11px] font-mono" style={{ color: "var(--muted)" }}>
                  size {selectedDoc.chunk_size} / overlap {selectedDoc.chunk_overlap}
                </span>
              )}
            </div>
            <div className="space-y-2.5 max-h-[540px] overflow-y-auto pr-1">
              {chunks.map((c) => (
                <div key={c.id} className="card-subtle p-3.5 space-y-1.5">
                  <div className="flex items-center justify-between text-[10px] font-mono" style={{ color: "var(--muted)" }}>
                    <span>chunk #{c.chunk_index} · page {c.page_number}</span>
                    <span>~{c.token_count} tokens</span>
                  </div>
                  <p className="text-xs leading-relaxed" style={{ color: "var(--text-secondary)" }}>{c.content}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </AppShell>
  );
}

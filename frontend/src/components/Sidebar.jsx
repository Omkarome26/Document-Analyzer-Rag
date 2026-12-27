import { useRef } from "react";
import { FileText, Plus, Trash2, Layers } from "lucide-react";

export default function Sidebar({ documents, onAdd, onClear, busy }) {
  const inputRef = useRef(null);
  const totals = documents.reduce((a, d) => ({ pages: a.pages + d.pages, chunks: a.chunks + d.chunks }), { pages: 0, chunks: 0 });

  return (
    <aside className="glass flex h-full w-[280px] shrink-0 flex-col border-y-0 border-l-0 p-5">
      <div className="mb-6 flex items-center gap-2.5">
        <div className="rounded-lg bg-indigo-500/20 p-2 text-indigo-300"><Layers size={18} /></div>
        <h1 className="text-[15px] font-bold leading-tight text-white">Document Analyzer<br /><span className="font-medium text-slate-400">RAG Assistant</span></h1>
      </div>

      <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
        <span>Documents ({documents.length})</span>
        <button disabled={busy} onClick={() => inputRef.current?.click()} className="flex items-center gap-1 text-indigo-300 hover:text-indigo-200 disabled:opacity-40">
          <Plus size={14} /> Add
        </button>
        <input ref={inputRef} type="file" accept=".pdf,.txt" hidden onChange={(e) => { e.target.files[0] && onAdd(e.target.files[0]); e.target.value = ""; }} />
      </div>

      <div className="-mr-2 flex-1 space-y-2 overflow-y-auto pr-2">
        {documents.length === 0 && <p className="mt-6 text-sm text-slate-500">No documents yet. Upload one to begin.</p>}
        {documents.map((d) => (
          <div key={d.name} className="rounded-xl border border-white/10 bg-white/[0.03] p-3">
            <div className="flex items-center gap-2 text-sm text-slate-100">
              <FileText size={15} className="shrink-0 text-indigo-300" />
              <span className="truncate">{d.name}</span>
            </div>
            <p className="mt-1.5 text-xs text-slate-400">{d.pages} pages, {d.chunks} chunks{d.images > 0 && `, ${d.images} images`}</p>
          </div>
        ))}
      </div>

      {documents.length > 0 && (
        <p className="mb-3 mt-4 text-xs text-slate-500">Indexed in total: {totals.pages} pages, {totals.chunks} chunks</p>
      )}
      <button
        onClick={onClear}
        disabled={documents.length === 0 || busy}
        className="flex items-center justify-center gap-2 rounded-xl border border-rose-400/30 px-3 py-2.5 text-sm text-rose-300 transition hover:bg-rose-500/10 disabled:opacity-30"
      >
        <Trash2 size={15} /> Clear session
      </button>
    </aside>
  );
}

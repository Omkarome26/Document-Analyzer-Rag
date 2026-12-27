import { useRef, useState } from "react";
import { UploadCloud } from "lucide-react";

const MAX_MB = 10;

export function validate(file) {
  const ok = /\.(pdf|txt)$/i.test(file.name);
  if (!ok) return "Only PDF and TXT files are supported.";
  if (file.size > MAX_MB * 1024 * 1024) return `File must be smaller than ${MAX_MB} MB.`;
  return null;
}

export default function UploadZone({ onFile, error }) {
  const inputRef = useRef(null);
  const [drag, setDrag] = useState(false);

  const handle = (file) => file && onFile(file);

  return (
    <div className="w-full max-w-xl">
      <div
        role="button"
        tabIndex={0}
        onClick={() => inputRef.current?.click()}
        onKeyDown={(e) => e.key === "Enter" && inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); handle(e.dataTransfer.files[0]); }}
        className={`glass flex cursor-pointer flex-col items-center rounded-3xl border-2 border-dashed px-8 py-16 text-center transition ${
          drag ? "scale-[1.02] border-indigo-400 bg-indigo-500/10" : "border-white/15 hover:border-indigo-400/60"
        }`}
      >
        <div className="mb-5 rounded-2xl bg-indigo-500/15 p-4 text-indigo-300">
          <UploadCloud size={34} />
        </div>
        <h2 className="text-xl font-semibold text-white">Drop a PDF or TXT file here</h2>
        <p className="mt-2 text-sm text-slate-400">or click to browse. Up to {MAX_MB} MB. Your files stay on this machine.</p>
        <input ref={inputRef} type="file" accept=".pdf,.txt" hidden onChange={(e) => { handle(e.target.files[0]); e.target.value = ""; }} />
      </div>
      {error && <p className="mt-3 text-center text-sm text-rose-300">{error}</p>}
    </div>
  );
}

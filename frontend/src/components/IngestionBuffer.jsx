import { motion } from "framer-motion";
import { FileText, Scissors, Image as ImageIcon, Cpu, CheckCircle2, Loader2 } from "lucide-react";

const STEPS = [
  { icon: FileText, label: "Reading document..." },
  { icon: Scissors, label: "Chunking text..." },
  { icon: ImageIcon, label: "Scanning images..." },
  { icon: Cpu, label: "Generating vector embeddings..." },
  { icon: CheckCircle2, label: "Ready to analyze!" },
];

export default function IngestionBuffer({ step, fileName }) {
  const progress = ((step + 1) / STEPS.length) * 100;
  const done = step === STEPS.length - 1;

  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.97 }}
      animate={{ opacity: 1, scale: 1 }}
      exit={{ opacity: 0, scale: 0.97 }}
      className="glass w-full max-w-lg rounded-2xl p-7"
    >
      <p className="mb-1 truncate text-sm text-slate-400">{fileName}</p>
      <h3 className="mb-6 text-lg font-semibold text-white">
        {done ? "Document indexed" : "Preparing your document"}
      </h3>

      <ul className="space-y-3">
        {STEPS.map(({ icon: Icon, label }, i) => {
          const active = i === step;
          const complete = i < step || done;
          return (
            <li key={label} className="flex items-center gap-3">
              <motion.span
                animate={active && !done ? { scale: [1, 1.15, 1] } : { scale: 1 }}
                transition={{ repeat: Infinity, duration: 1.2 }}
                className={`flex h-9 w-9 items-center justify-center rounded-xl border transition-colors ${
                  complete
                    ? "border-emerald-400/40 bg-emerald-400/10 text-emerald-300"
                    : active
                    ? "border-indigo-400/60 bg-indigo-500/20 text-indigo-200"
                    : "border-white/10 text-slate-600"
                }`}
              >
                {active && !done ? <Loader2 size={17} className="animate-spin" /> : <Icon size={17} />}
              </motion.span>
              <span className={`text-sm ${active || complete ? "text-slate-100" : "text-slate-600"}`}>{label}</span>
            </li>
          );
        })}
      </ul>

      <div className="mt-7 h-2 overflow-hidden rounded-full bg-white/10">
        <motion.div
          className={`h-full rounded-full bg-gradient-to-r from-indigo-500 to-violet-400 ${done ? "" : "animate-pulse"}`}
          animate={{ width: `${progress}%` }}
          transition={{ duration: 0.7, ease: "easeOut" }}
        />
      </div>
    </motion.div>
  );
}

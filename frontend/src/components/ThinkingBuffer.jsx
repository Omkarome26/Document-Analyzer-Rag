import { useEffect, useState } from "react";
import { motion } from "framer-motion";

const PHASES = ["Searching document vectors...", "Synthesizing answer..."];

export default function ThinkingBuffer() {
  const [phase, setPhase] = useState(0);
  useEffect(() => {
    const t = setTimeout(() => setPhase(1), 1800);
    return () => clearTimeout(t);
  }, []);

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="max-w-2xl space-y-4">
      <div className="inline-flex items-center gap-3 rounded-full border border-indigo-400/30 bg-indigo-500/10 px-4 py-2 text-sm text-indigo-200 animate-glow">
        <span className="flex gap-1">
          {[0, 1, 2].map((i) => (
            <span key={i} className="h-1.5 w-1.5 animate-wave rounded-full bg-indigo-300" style={{ animationDelay: `${i * 0.15}s` }} />
          ))}
        </span>
        {PHASES[phase]}
      </div>
      <div className="glass space-y-2.5 rounded-2xl p-4">
        <div className="shimmer-line h-3 w-[92%]" />
        <div className="shimmer-line h-3 w-[78%]" />
        <div className="shimmer-line h-3 w-[55%]" />
      </div>
    </motion.div>
  );
}

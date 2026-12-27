import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ChevronDown, FileText, Image as ImageIcon } from "lucide-react";

export default function CitationCard({ source, index }) {
  const [open, setOpen] = useState(false);
  const isImage = source.kind === "image";
  const Icon = isImage ? ImageIcon : FileText;
  return (
    <div className="glass overflow-hidden rounded-xl">
      <button onClick={() => setOpen(!open)} className="flex w-full items-center gap-3 px-3.5 py-2.5 text-left text-sm hover:bg-white/5">
        <Icon size={15} className="shrink-0 text-indigo-300" />
        <span className="truncate text-slate-200">[{index}] {source.doc}</span>
        <span className="ml-auto shrink-0 rounded-md bg-indigo-500/20 px-2 py-0.5 text-xs text-indigo-200">
          {isImage ? "Image, " : ""}Page {source.page}
        </span>
        <span className="shrink-0 text-xs text-slate-500">{Math.round(source.score * 100)}% relevant</span>
        <motion.span animate={{ rotate: open ? 180 : 0 }}><ChevronDown size={16} className="text-slate-400" /></motion.span>
      </button>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div initial={{ height: 0 }} animate={{ height: "auto" }} exit={{ height: 0 }} className="overflow-hidden">
            <div className="flex gap-3 border-t border-white/10 px-4 py-3">
              {source.thumb && (
                <img src={`data:image/jpeg;base64,${source.thumb}`} alt="Image from the document" className="h-24 w-auto shrink-0 rounded-lg border border-white/10" />
              )}
              <p className="text-sm italic leading-relaxed text-slate-400">"{source.text}"</p>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

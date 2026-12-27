import { useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";
import { Send, Sparkles, User } from "lucide-react";
import CitationCard from "./CitationCard.jsx";
import ThinkingBuffer from "./ThinkingBuffer.jsx";

export default function ChatPanel({ messages, thinking, onSend }) {
  const [text, setText] = useState("");
  const endRef = useRef(null);
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, thinking]);

  const submit = (e) => {
    e.preventDefault();
    if (!text.trim() || thinking) return;
    onSend(text.trim());
    setText("");
  };

  return (
    <div className="flex h-full w-full flex-col">
      <div className="flex-1 space-y-6 overflow-y-auto px-8 py-8">
        {messages.length === 0 && (
          <div className="mx-auto mt-24 max-w-md text-center">
            <Sparkles className="mx-auto mb-4 text-indigo-300" size={30} />
            <h2 className="text-xl font-semibold text-white">Ask anything about your documents</h2>
            <p className="mt-2 text-sm text-slate-400">Answers come only from your files, with the page and passage they were taken from.</p>
          </div>
        )}

        {messages.map((m, i) =>
          m.role === "user" ? (
            <motion.div key={i} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="ml-auto flex max-w-2xl items-start gap-3">
              <div className="rounded-2xl rounded-tr-sm bg-indigo-500/80 px-4 py-2.5 text-sm text-white">{m.text}</div>
              <User size={18} className="mt-2 shrink-0 text-slate-500" />
            </motion.div>
          ) : (
            <motion.div key={i} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="max-w-2xl space-y-3">
              <div className={`glass rounded-2xl rounded-tl-sm px-4 py-3 text-sm leading-relaxed whitespace-pre-wrap ${m.error ? "border-rose-400/30 text-rose-200" : "text-slate-100"}`}>
                {m.text}
              </div>
              {m.sources?.length > 0 && (
                <div className="space-y-2">
                  <p className="text-xs text-slate-500">Sources</p>
                  {m.sources.map((s, j) => <CitationCard key={j} source={s} index={j + 1} />)}
                </div>
              )}
            </motion.div>
          )
        )}
        {thinking && <ThinkingBuffer />}
        <div ref={endRef} />
      </div>

      <form onSubmit={submit} className="px-8 pb-6">
        <div className="glass flex items-center gap-3 rounded-2xl p-2 pl-5 focus-within:border-indigo-400/60">
          <input
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Ask a question about your documents"
            className="flex-1 bg-transparent text-sm text-white outline-none placeholder:text-slate-500"
          />
          <button disabled={!text.trim() || thinking} className="rounded-xl bg-indigo-500 p-2.5 text-white transition hover:bg-indigo-400 disabled:opacity-30">
            <Send size={16} />
          </button>
        </div>
      </form>
    </div>
  );
}

import { useEffect, useRef, useState } from "react";
import { AnimatePresence } from "framer-motion";
import Sidebar from "./components/Sidebar.jsx";
import UploadZone, { validate } from "./components/UploadZone.jsx";
import IngestionBuffer from "./components/IngestionBuffer.jsx";
import ChatPanel from "./components/ChatPanel.jsx";
import { getDocuments, resetSession, streamAnswer, uploadFile } from "./api.js";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export default function App() {
  const [documents, setDocuments] = useState([]);
  const [messages, setMessages] = useState([]);
  const [ingest, setIngest] = useState(null); // { name, step }
  const [thinking, setThinking] = useState(false);
  const [uploadError, setUploadError] = useState("");
  const timers = useRef([]);

  useEffect(() => { getDocuments().then((d) => setDocuments(d.documents)).catch(() => {}); }, []);

  const handleFile = async (file) => {
    const problem = validate(file);
    if (problem) return setUploadError(problem);
    setUploadError("");
    setIngest({ name: file.name, step: 0 });

    // Steps 0-1 advance on a timer; step 2 holds until the server responds.
    timers.current = [setTimeout(() => setIngest({ name: file.name, step: 1 }), 800),
                      setTimeout(() => setIngest({ name: file.name, step: 2 }), 1600),
                      setTimeout(() => setIngest({ name: file.name, step: 3 }), 8000)];
    try {
      const [doc] = await Promise.all([uploadFile(file), sleep(2400)]);
      timers.current.forEach(clearTimeout);
      setIngest({ name: file.name, step: 4 });
      await sleep(1000);
      setDocuments((prev) => [...prev.filter((d) => d.name !== doc.name), doc]);
    } catch (err) {
      timers.current.forEach(clearTimeout);
      setUploadError(err.message);
    } finally {
      setIngest(null);
    }
  };

  const handleSend = async (question) => {
    const history = messages
      .filter((m) => !m.error)
      .slice(-6)
      .map((m) => ({ role: m.role === "ai" ? "assistant" : "user", content: m.text }));
    setMessages((m) => [...m, { role: "user", text: question }]);
    setThinking(true);

    let sources = [];
    let started = false;
    const append = (token) =>
      setMessages((m) => {
        const last = m[m.length - 1];
        if (last?.role === "ai" && last.streaming) return [...m.slice(0, -1), { ...last, text: last.text + token }];
        return [...m, { role: "ai", text: token, sources, streaming: true }];
      });
    try {
      await streamAnswer(question, history, {
        onSources: (s) => { sources = s; },
        onToken: (t) => { if (!started) { started = true; setThinking(false); } append(t); },
      });
    } catch (err) {
      setMessages((m) => [...m, { role: "ai", text: err.message, error: true }]);
    } finally {
      setThinking(false);
      setMessages((m) => m.map((x) => (x.streaming ? { ...x, streaming: false } : x)));
    }
  };

  const handleClear = async () => {
    await resetSession();
    setDocuments([]);
    setMessages([]);
    setUploadError("");
  };

  return (
    <div className="flex h-full">
      <Sidebar documents={documents} onAdd={handleFile} onClear={handleClear} busy={!!ingest || thinking} />
      <main className="flex flex-1 items-center justify-center overflow-hidden">
        <AnimatePresence mode="wait">
          {ingest ? (
            <IngestionBuffer key="ingest" step={ingest.step} fileName={ingest.name} />
          ) : documents.length === 0 ? (
            <UploadZone key="upload" onFile={handleFile} error={uploadError} />
          ) : (
            <div key="chat-wrap" className="flex h-full w-full flex-col">
              {uploadError && (
                <div className="mx-8 mt-4 flex items-center justify-between rounded-xl border border-rose-400/30 bg-rose-500/10 px-4 py-2 text-xs text-rose-200">
                  <span>{uploadError}</span>
                  <button onClick={() => setUploadError("")} className="ml-4 text-rose-300 hover:text-white">Dismiss</button>
                </div>
              )}
              <div className="min-h-0 flex-1">
                <ChatPanel key="chat" messages={messages} thinking={thinking} onSend={handleSend} />
              </div>
            </div>
          )}
        </AnimatePresence>
      </main>
    </div>
  );
}

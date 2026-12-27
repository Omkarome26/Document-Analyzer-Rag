async function request(url, options) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg = typeof data.detail === "string"
      ? data.detail
      : res.status >= 500
      ? "Backend is starting or unavailable. Please wait a few seconds and try again."
      : `Request failed (${res.status})`;
    throw new Error(msg);
  }
  return data;
}

export const getDocuments = () => request("/api/documents");

export const uploadFile = (file) => {
  const form = new FormData();
  form.append("file", file);
  return request("/api/upload", { method: "POST", body: form });
};

export const resetSession = () => request("/api/reset", { method: "POST" });

// Streams the answer over Server-Sent Events.
export async function streamAnswer(question, history, { onSources, onToken }) {
  const res = await fetch("/api/ask/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, history }),
  });
  if (!res.ok || !res.body) {
    const data = await res.json().catch(() => ({}));
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop();
    for (const part of parts) {
      const event = /event: (.*)/.exec(part)?.[1];
      const raw = /data: (.*)/s.exec(part)?.[1];
      if (!event || !raw) continue;
      const payload = JSON.parse(raw);
      if (event === "sources") onSources(payload);
      else if (event === "token") onToken(payload);
      else if (event === "error") throw new Error(payload.message);
    }
  }
}

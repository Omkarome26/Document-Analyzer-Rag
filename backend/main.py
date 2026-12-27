"""FastAPI backend for the Document Analyzer RAG Assistant."""
import json
from typing import List

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

load_dotenv()

from rag_engine import RAGEngine  # noqa: E402  (after load_dotenv)

MAX_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED = (".pdf", ".txt")

app = FastAPI(title="Document Analyzer RAG Assistant")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = RAGEngine()  # loads models once and restores any saved index


class Turn(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class AskBody(BaseModel):
    question: str
    history: List[Turn] = []


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.get("/api/documents")
def documents():
    return {"documents": engine.list_documents()}


@app.post("/api/upload")
def upload(file: UploadFile = File(...)):
    name = file.filename or "document"
    if not name.lower().endswith(ALLOWED):
        raise HTTPException(400, "Only PDF and TXT files are supported.")
    data = file.file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 10 MB.")
    if not data:
        raise HTTPException(400, "The file is empty.")
    try:
        return engine.add_document(name, data)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(500, f"Could not process the file: {e}")


@app.post("/api/ask/stream")
def ask_stream(body: AskBody):
    q = body.question.strip()
    if not q:
        raise HTTPException(400, "Question is empty.")
    history = [t.model_dump() for t in body.history if t.content.strip()]

    def events():
        try:
            for event, data in engine.ask_stream(q, history):
                yield sse(event, data)
        except Exception as e:
            yield sse("error", {"message": str(e)})
        yield sse("done", {})

    return StreamingResponse(
        events(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/reset")
def reset():
    engine.reset()
    return {"ok": True}

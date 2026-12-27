# Document Analyzer RAG Assistant (v2)

Upload PDF/TXT files, ask questions, get streamed answers grounded in your documents, with page-level citations.
Images inside PDFs (charts, diagrams, screenshots, scanned pages) are read and searchable too.

## What's new in v2
- **Image understanding:** every embedded image is OCR'd locally (RapidOCR) and, if an API key is set, described by a vision model. The text becomes searchable chunks; citations show the image thumbnail.
- **Scanned PDFs:** pages without selectable text are rendered and OCR'd.
- **Streaming answers**, **conversation memory** with follow-up query rewriting, **persistent index** (survives restarts, stored in `backend/data/`), **cross-encoder re-ranking**, and a **"not found" threshold** that skips the LLM when nothing relevant exists.

## Run the backend (Python 3.10+)
```bash
cd backend
python -m venv .venv
.venv\Scripts\activate          # Windows   |   source .venv/bin/activate  (Mac/Linux)
pip install -r requirements.txt
copy .env.example .env          # Mac/Linux: cp .env.example .env  -> then add your API key
uvicorn main:app --reload --port 8000
```
First start downloads two small models (embedder about 90 MB, re-ranker about 90 MB) and the OCR models ship inside the pip package.

## Run the frontend (Node 18+)
```bash
cd frontend
npm install
npm run dev
```
Open http://localhost:5173

## Configuration (`backend/.env`)
| Variable | Meaning |
|---|---|
| LLM_PROVIDER / LLM_API_KEY / LLM_MODEL | Chat model (groq or openai) |
| VISION_MODEL | Model that describes images. Empty = provider default, `off` = OCR only |
| MIN_SCORE | Similarity threshold for "found" (default 0.1) |

## Chapter-aware retrieval
- **Heading & metadata tracking:** Chapters (`CHAPTER <n>` + title) and numbered sections (e.g. `2.4 Objectives of the Project`) are detected during PDF ingestion and stored on both text and image chunks. Repeated headers/footers (appearing on >= 60% of pages in 4+ page PDFs) are stripped before chunking.
- **Figure captions & fallback page rendering:** Figure/table captions are extracted per page and prepended to image chunks on that page. Sparse figure pages (< 600 chars with no extracted embedded images) are automatically rendered as whole pages for OCR and vision description.
- **Query routing:**
  - **Chapter route:** Questions mentioning `"chapter <n>"` or a known chapter title gather all chunks for that chapter in page order (up to 6 image chunks first, then evenly spaced text chunks up to ~7000 chars), bypassing `MIN_SCORE`.
  - **Broad route:** Summary/overview questions retrieve 20 candidates and re-rank to top 8 without the `MIN_SCORE` gate.
  - **Normal route:** Standard FAISS retrieval (10 candidates), `MIN_SCORE` gate, and cross-encoder re-rank to top 3.
- **Upgrading an existing index:** Saved indexes created before chapter-aware chunking lack the `ctx` field and are automatically discarded on startup. Delete `backend/data/` and re-upload your documents once to rebuild the index with chapter metadata.

## API
| Method | Endpoint | Purpose |
|---|---|---|
| POST | /api/upload | Extract text and images, chunk, embed, index |
| POST | /api/ask/stream | Streamed answer (SSE) with sources |
| GET | /api/documents | List indexed documents |
| POST | /api/reset | Clear the session and saved index |

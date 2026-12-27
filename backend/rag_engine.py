"""RAG engine with chapter awareness, image understanding, persistence, re-ranking, and streaming.

Pipeline: extract text (+ header/footer cleaning, chapter/section/caption metadata, OCR scanned pages)
-> read images (OCR + vision description, whole-page fallback for figure pages)
-> contextual chunks -> embed -> FAISS -> route query (chapter / broad / normal) -> LLM (streamed).
"""
import base64
from collections import Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re

import faiss
import numpy as np
import pypdfium2 as pdfium
from openai import OpenAI
from PIL import Image
from pypdf import PdfReader
from rapidocr_onnxruntime import RapidOCR
from sentence_transformers import CrossEncoder, SentenceTransformer

CHUNK_SIZE, CHUNK_OVERLAP = 500, 50
TOP_K, CANDIDATES = 3, 10
TOP_K_BROAD, CANDIDATES_BROAD = 8, 20
CHAPTER_CTX_LIMIT = 7000
CHAPTER_MAX_IMAGES = 6
CHAPTER_MAX_SOURCES = 6
MAX_IMAGES = 30          # per document (limits time / API cost)
MIN_IMG_SIDE = 80        # skip icons and decorations
FALLBACK_TEXT_LIMIT = 600
HISTORY_TURNS = 6
NOT_FOUND = "I couldn't find this in the uploaded documents."
DATA_DIR = Path(__file__).parent / "data"

SYSTEM_PROMPT = (
    "You are a document analysis assistant. Answer ONLY using the provided context. "
    f"If the answer is not found in the context, reply exactly: \"{NOT_FOUND}\" "
    "Context may include descriptions and OCR text of images, marked 'Image description' or "
    "'Text inside image'; treat them as part of the document. Do not use outside knowledge. "
    "When the context contains chapter or section material, explain it clearly in a structured way "
    "using plain-text section labels ending with a colon and numbered points (1., 2., 3.) while still "
    "using only the provided context. If the chapter mostly consists of figures, explain each figure in "
    "order using its caption and image description. Write in plain text only: do NOT use Markdown symbols "
    "such as #, -, *, or ** anywhere in your response. Be concise and mention page numbers when helpful."
)
VISION_PROMPT = (
    "This image comes from a document. Describe it in 3-5 sentences. Transcribe any visible text. "
    "If it is a chart or table, state its type, axes and key values. "
    "If this is a software screenshot, list visible buttons, labels, panels, colours and any results "
    "or numbers shown, and say what the screen demonstrates."
)
PROVIDERS = {
    "openai": {"base_url": None, "model": "gpt-4o-mini", "vision": "gpt-4o-mini"},
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.1-8b-instant",
        "vision": "meta-llama/llama-4-scout-17b-16e-instruct",
    },
}

CHAPTER_INLINE_RE = re.compile(r"^\s*chapter\s+(\d+)\s*[:\-–—]\s*(.+)$", re.I)
CHAPTER_HEAD_RE = re.compile(r"^\s*chapter\s+(\d+)\s*$", re.I)
ABSTRACT_RE = re.compile(r"^\s*abstract\s*$", re.I)
SECTION_RE = re.compile(r"^\s*(\d+\.\d+(?:\.\d+)?)\s+([A-Z][^\r\n]{1,80})$")
CAPTION_RE = re.compile(r"(?im)^\s*(figure|fig\.|table)\s*\d+(\.\d+)?\s*[:.\-].*$")
TOC_LEADER_RE = re.compile(r"\.{3,}|(?:\.\s){3,}")
QUERY_CHAPTER_RE = re.compile(r"\bchapter\s+(\d+)\b", re.I)
BROAD_RE = re.compile(
    r"\b(summarize|summarise|summary|overview|what is this(?: (?:document|report|project|file|pdf))? about|"
    r"tell me about(?: this| the)?|explain (?:the|this) (?:document|report|project|file|pdf))\b",
    re.I,
)


class RAGEngine:
    def __init__(self):
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.ocr = RapidOCR()
        self.dim = self.embedder.get_sentence_embedding_dimension()
        self._disabled_vision_models = set()
        self._empty()
        self._load()

    # ---------- state & persistence ----------
    def _empty(self):
        self.index = faiss.IndexFlatIP(self.dim)  # cosine on normalized vectors
        self.chunks, self.documents = [], {}

    def _save(self):
        DATA_DIR.mkdir(exist_ok=True)
        faiss.write_index(self.index, str(DATA_DIR / "index.faiss"))
        (DATA_DIR / "store.json").write_text(
            json.dumps({"chunks": self.chunks, "documents": self.documents}), encoding="utf-8"
        )

    def _load(self):
        idx, store = DATA_DIR / "index.faiss", DATA_DIR / "store.json"
        if idx.exists() and store.exists():
            try:
                saved = json.loads(store.read_text(encoding="utf-8"))
                chunks = saved["chunks"]
                if any("ctx" not in c for c in chunks):
                    print("[load] Legacy index lacks 'ctx'; discarding saved index.")
                    self._empty()
                    return
                index = faiss.read_index(str(idx))
                if index.ntotal != len(chunks):
                    self._empty()
                    return
                self.index = index
                self.chunks, self.documents = chunks, saved["documents"]
            except Exception:
                self._empty()

    def reset(self):
        self._empty()
        for f in ("index.faiss", "store.json"):
            (DATA_DIR / f).unlink(missing_ok=True)

    def list_documents(self):
        return [{"name": n, **meta} for n, meta in self.documents.items()]

    # ---------- LLM clients ----------
    def _has_key(self):
        key = os.getenv("LLM_API_KEY")
        return bool(key) and key != "your_api_key_here"

    def _client(self):
        if not self._has_key():
            raise RuntimeError("LLM_API_KEY is missing. Add it to backend/.env and restart.")
        cfg = PROVIDERS.get(os.getenv("LLM_PROVIDER", "groq").lower(), PROVIDERS["groq"])
        return OpenAI(api_key=os.getenv("LLM_API_KEY"), base_url=cfg["base_url"]), os.getenv("LLM_MODEL", cfg["model"])

    def _vision_model(self):
        v = os.getenv("VISION_MODEL", "").strip()
        if v.lower() == "off":
            return ""
        return v or PROVIDERS.get(os.getenv("LLM_PROVIDER", "groq").lower(), PROVIDERS["groq"])["vision"]

    # ---------- image understanding ----------
    def _ocr(self, img: Image.Image) -> str:
        try:
            t = img.convert("RGB")
            t.thumbnail((1600, 1600))
            result, _ = self.ocr(np.array(t))
        except Exception:
            return ""
        return " ".join(r[1] for r in result) if result else ""

    @staticmethod
    def _jpeg_b64(img: Image.Image, side: int, quality: int) -> str:
        t = img.convert("RGB")
        t.thumbnail((side, side))
        buf = io.BytesIO()
        t.save(buf, "JPEG", quality=quality)
        return base64.b64encode(buf.getvalue()).decode()

    def _describe(self, img: Image.Image) -> str:
        """Vision-LLM caption. Returns '' on any failure so OCR-only still works."""
        model = self._vision_model()
        if not model or model in self._disabled_vision_models or not self._has_key():
            return ""
        try:
            client, _ = self._client()
            url = "data:image/jpeg;base64," + self._jpeg_b64(img, 1024, 80)
            r = client.chat.completions.create(
                model=model, max_tokens=300, timeout=15.0,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": VISION_PROMPT},
                    {"type": "image_url", "image_url": {"url": url}},
                ]}],
            )
            return (r.choices[0].message.content or "").strip()
        except Exception as e:
            msg = str(e)
            if any(tok in msg for tok in ("model_not_found", "does not exist", "404", "401")):
                self._disabled_vision_models.add(model)
                print(f"[vision disabled] {model}: {e} (using local OCR only for remaining images)")
            else:
                print(f"[vision error] {model}: {e}")
            return ""

    # ---------- text cleaning, headings & captions ----------
    @staticmethod
    def _norm_line(line: str) -> str:
        return " ".join(re.sub(r"\d+", "#", line.strip().lower()).split())

    @classmethod
    def _is_structural_heading(cls, line: str) -> bool:
        s = line.strip()
        return bool(
            CHAPTER_HEAD_RE.match(s)
            or CHAPTER_INLINE_RE.match(s)
            or SECTION_RE.match(s)
            or CAPTION_RE.match(s)
        )

    @classmethod
    def clean_headers_footers(cls, pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
        """Drop lines repeated on >= 60% of pages when a PDF has 4+ pages."""
        if len(pages) < 4:
            return pages
        counts = Counter()
        for _, text in pages:
            norms = {
                cls._norm_line(ln)
                for ln in text.splitlines()
                if ln.strip() and not cls._is_structural_heading(ln)
            }
            for norm in norms:
                if norm:
                    counts[norm] += 1
        threshold = 0.6 * len(pages)
        repeated = {norm for norm, cnt in counts.items() if cnt >= threshold}
        if not repeated:
            return pages
        cleaned = []
        for page_no, text in pages:
            kept = [
                ln for ln in text.splitlines()
                if not ln.strip() or cls._is_structural_heading(ln) or cls._norm_line(ln) not in repeated
            ]
            cleaned.append((page_no, "\n".join(kept).strip()))
        return cleaned

    @staticmethod
    def extract_captions(text: str) -> list[str]:
        return [m.group(0).strip() for m in CAPTION_RE.finditer(text or "")]

    @staticmethod
    def _parse_page_segments(page_no: int, text: str, state: dict):
        """Split a page into segments at chapter/section headings, updating `state` in place."""
        lines = (text or "").splitlines()
        segments = []
        buf = []

        def flush():
            joined = "\n".join(buf).strip()
            if joined:
                segments.append({
                    "page": page_no,
                    "text": joined,
                    "kind": "text",
                    "chapter": state["chapter"],
                    "chapter_title": state["chapter_title"],
                    "section": state["section"],
                })
            buf.clear()

        i = 0
        while i < len(lines):
            raw = lines[i]
            s = raw.strip()
            if not s or TOC_LEADER_RE.search(s):
                buf.append(raw)
                i += 1
                continue

            m_inline = CHAPTER_INLINE_RE.match(s)
            m_head = CHAPTER_HEAD_RE.match(s) if not m_inline else None
            if m_inline:
                flush()
                state["chapter"] = int(m_inline.group(1))
                state["chapter_title"] = m_inline.group(2).strip()
                state["section"] = None
                buf.append(raw)
                i += 1
                continue

            if m_head:
                # Look ahead to next non-empty line for the chapter title
                j = i + 1
                while j < len(lines) and not lines[j].strip():
                    j += 1
                next_s = lines[j].strip() if j < len(lines) else ""
                if next_s and not TOC_LEADER_RE.search(next_s) and not SECTION_RE.match(next_s):
                    flush()
                    state["chapter"] = int(m_head.group(1))
                    state["chapter_title"] = next_s
                    state["section"] = None
                    buf.append(raw)
                    buf.append(lines[j])
                    i = j + 1
                    continue

            if state["chapter"] is None and ABSTRACT_RE.match(s):
                flush()
                state["chapter_title"] = "Abstract"
                state["section"] = None
                buf.append(raw)
                i += 1
                continue

            m_sec = SECTION_RE.match(s)
            if m_sec:
                flush()
                state["section"] = f"{m_sec.group(1)} {m_sec.group(2).strip()}"
                buf.append(raw)
                i += 1
                continue

            buf.append(raw)
            i += 1

        flush()
        return segments

    @classmethod
    def parse_pages_to_pieces(cls, pages: list[tuple[int, str]]):
        """Clean headers/footers and parse all text pages into metadata-rich pieces."""
        cleaned = cls.clean_headers_footers(pages)
        state = {"chapter": None, "chapter_title": "", "section": None}
        all_pieces = []
        page_meta = {}
        for page_no, text in cleaned:
            segs = cls._parse_page_segments(page_no, text, state)
            captions = cls.extract_captions(text)
            page_meta[page_no] = {
                "chapter": state["chapter"],
                "chapter_title": state["chapter_title"],
                "section": state["section"],
                "captions": captions,
                "text_len": len(text.strip()),
            }
            if len(text.strip()) >= 20:
                all_pieces.extend(segs)
            elif captions:
                # Preserve caption-only text even on sparse figure pages
                all_pieces.extend(segs)
        return all_pieces, page_meta, cleaned

    @staticmethod
    def format_ctx(doc: str, page: int, text: str, chapter=None, chapter_title: str = "", section=None) -> str:
        parts = [doc]
        if chapter is not None:
            parts.append(f"Chapter {chapter}: {chapter_title}" if chapter_title else f"Chapter {chapter}")
        elif chapter_title:
            parts.append(chapter_title)
        if section:
            parts.append(f"Section {section}")
        parts.append(f"Page {page}")
        return f"{' | '.join(parts)}\n{text}"

    @staticmethod
    def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
        text = " ".join(text.split())
        step = size - overlap
        return [text[i:i + size] for i in range(0, len(text), step) if text[i:i + size].strip()]

    @classmethod
    def pieces_to_chunks(cls, filename: str, pieces: list[dict]) -> list[dict]:
        """Split extracted pieces into overlapping chunks carrying chapter/section metadata and `ctx`."""
        chunks = []
        for p in pieces:
            ch = p.get("chapter")
            ch_title = p.get("chapter_title", "")
            sec = p.get("section")
            for t in cls.split_text(p["text"]):
                c = {
                    "doc": filename,
                    "page": p["page"],
                    "text": t,
                    "ctx": cls.format_ctx(filename, p["page"], t, ch, ch_title, sec),
                    "kind": p.get("kind", "text"),
                    "chapter": ch,
                    "chapter_title": ch_title,
                    "section": sec,
                }
                if p.get("thumb"):
                    c["thumb"] = p["thumb"]
                chunks.append(c)
        return chunks

    # ---------- image & document extraction ----------
    def _build_image_piece(self, pil: Image.Image, page_no: int, meta: dict, stats: dict, allow_caption_only: bool = False):
        ocr_text = self._ocr(pil)
        desc = self._describe(pil)
        parts = []
        if desc:
            parts.append(f"Image description: {desc}")
        if len(ocr_text) >= 10:
            parts.append(f"Text inside image: {ocr_text}")

        captions = meta.get("captions") or []
        if not parts and not (allow_caption_only and captions):
            stats["skipped"].append(f"p.{page_no}: no OCR text or vision description")
            return None

        if desc:
            stats["described"] += 1
        elif len(ocr_text) >= 10:
            stats["ocr_only"] += 1

        body = " ".join(parts)
        if captions:
            prefix = f"Figure captions on this page: {' | '.join(captions)}."
            body = f"{prefix} {body}".strip()

        return {
            "page": page_no,
            "text": body,
            "kind": "image",
            "thumb": self._jpeg_b64(pil, 240, 70),
            "chapter": meta.get("chapter"),
            "chapter_title": meta.get("chapter_title", ""),
            "section": meta.get("section"),
        }

    def extract(self, filename: str, data: bytes):
        """Return (pieces, page_count, image_count, stats)."""
        stats = {"found": 0, "described": 0, "ocr_only": 0, "failed": 0, "skipped": []}
        if not filename.lower().endswith(".pdf"):
            raw_text = data.decode("utf-8", errors="ignore").strip()
            pieces, _, _ = self.parse_pages_to_pieces([(1, raw_text)])
            return pieces, 1, 0, stats

        reader = PdfReader(io.BytesIO(data))
        pdf = pdfium.PdfDocument(data)
        raw_pages = [(i + 1, (p.extract_text() or "").strip()) for i, p in enumerate(reader.pages)]
        pieces, page_meta, _ = self.parse_pages_to_pieces(raw_pages)

        n_images, seen = 0, set()
        for i, page in enumerate(reader.pages):
            no = i + 1
            meta = page_meta[no]
            try:
                images = list(page.images)
                page_img_failed = 0
            except Exception as e:
                print(f"[image error] {filename} p.{no} listing images: {e}")
                stats["failed"] += 1
                stats["skipped"].append(f"p.{no}: listing failed ({e})")
                images = []
                page_img_failed = 1

            page_img_ok = 0
            for im in images:
                stats["found"] += 1
                if n_images >= MAX_IMAGES:
                    stats["skipped"].append(f"p.{no}: MAX_IMAGES ({MAX_IMAGES}) reached")
                    continue
                try:
                    digest = hashlib.md5(im.data).hexdigest()
                    if digest in seen:
                        stats["skipped"].append(f"p.{no}: duplicate image")
                        continue
                    seen.add(digest)
                    pil = im.image
                    if min(pil.size) < MIN_IMG_SIDE:
                        stats["skipped"].append(f"p.{no}: too small ({pil.size[0]}x{pil.size[1]})")
                        continue
                    piece = self._build_image_piece(pil, no, meta, stats)
                    if piece:
                        pieces.append(piece)
                        n_images += 1
                        page_img_ok += 1
                except Exception as e:
                    print(f"[image error] {filename} p.{no}: {e}")
                    stats["failed"] += 1
                    page_img_failed += 1
                    stats["skipped"].append(f"p.{no}: exception ({e})")

            # Fallback whole-page render for sparse / figure-heavy / scanned pages
            needs_fallback = (
                len(images) == 0
                or meta["text_len"] < 20
                or (page_img_ok == 0 and page_img_failed > 0)
            )
            if meta["text_len"] < FALLBACK_TEXT_LIMIT and needs_fallback:
                if n_images < MAX_IMAGES:
                    try:
                        pil = pdf[i].render(scale=2).to_pil()
                        piece = self._build_image_piece(pil, no, meta, stats, allow_caption_only=True)
                        if piece:
                            pieces.append(piece)
                            n_images += 1
                    except Exception as e:
                        print(f"[fallback page render error] {filename} p.{no}: {e}")
                        stats["failed"] += 1
                        stats["skipped"].append(f"p.{no}: fallback render failed ({e})")

        return pieces, len(reader.pages), n_images, stats

    def index_pieces(self, filename: str, pieces: list[dict], n_pages: int, n_images: int, size: int, stats: dict | None = None):
        """Chunk, embed (`ctx`), and store pre-extracted pieces in FAISS and metadata."""
        if filename in self.documents:
            raise ValueError("This document is already indexed.")
        stats = stats or {"found": n_images, "described": 0, "ocr_only": 0, "failed": 0, "skipped": []}
        new_chunks = self.pieces_to_chunks(filename, pieces)
        if not new_chunks:
            raise ValueError("No readable text or images with text were found in this file.")

        vecs = self.embedder.encode([c["ctx"] for c in new_chunks], normalize_embeddings=True, batch_size=32)
        self.index.add(np.asarray(vecs, dtype="float32"))
        self.chunks.extend(new_chunks)
        self.documents[filename] = {
            "pages": n_pages,
            "chunks": len(new_chunks),
            "images": n_images,
            "images_described": stats["described"],
            "images_failed": stats["failed"],
            "size": size,
        }
        self._save()

        text_chunks = sum(1 for c in new_chunks if c.get("kind") != "image")
        skipped_msg = "; ".join(stats["skipped"][:10]) if stats["skipped"] else "none"
        print(
            f"[ingest] {filename}: pages={n_pages}, text_chunks={text_chunks}, "
            f"images_found={stats['found']}, images_described={stats['described']}, "
            f"images_ocr_only={stats['ocr_only']}, images_failed={stats['failed']}, "
            f"images_skipped={len(stats['skipped'])} ({skipped_msg})"
        )
        return {"name": filename, **self.documents[filename]}

    def add_document(self, filename: str, data: bytes):
        if filename in self.documents:
            raise ValueError("This document is already indexed.")
        pieces, n_pages, n_images, stats = self.extract(filename, data)
        return self.index_pieces(filename, pieces, n_pages, n_images, len(data), stats)

    # ---------- retrieval & routing ----------
    def retrieve(self, question: str, k: int = CANDIDATES):
        q = self.embedder.encode([question], normalize_embeddings=True)
        scores, ids = self.index.search(np.asarray(q, dtype="float32"), min(k, self.index.ntotal))
        return [{**self.chunks[i], "cosine": float(s)} for s, i in zip(scores[0], ids[0]) if i != -1]

    def rerank(self, question: str, cands, top_k: int = TOP_K):
        logits = self.reranker.predict([(question, c["ctx"]) for c in cands])
        for c, s in zip(cands, logits):
            c["score"] = round(1 / (1 + math.exp(-float(s))), 3)
        return sorted(cands, key=lambda c: c["score"], reverse=True)[:top_k]

    def _known_chapters(self):
        """Return ordered list of unique (chapter_num, clean_title) found in indexed chunks."""
        seen = set()
        chapters = []
        for c in self.chunks:
            ch = c.get("chapter")
            title = (c.get("chapter_title") or "").strip()
            if ch is None and not title:
                continue
            key = (ch, title.lower())
            if key not in seen:
                seen.add(key)
                chapters.append((ch, title))
        return chapters

    def _match_chapter(self, query: str):
        """Return ('number', n) or ('title', (ch, title)) or None."""
        m = QUERY_CHAPTER_RE.search(query)
        if m:
            return ("number", int(m.group(1)))

        q_lower = query.lower()
        # Prefer longer chapter title matches first
        candidates = sorted(self._known_chapters(), key=lambda x: len(x[1]), reverse=True)
        for ch, title in candidates:
            clean = re.sub(r"^[\W_]+|[\W_]+$", "", title).lower()
            if len(clean) >= 4 and re.search(rf"\b{re.escape(clean)}\b", q_lower):
                return ("title", (ch, title))
        return None

    @staticmethod
    def format_source_block(idx: int, chunk: dict) -> str:
        parts = [f"Source {idx}", chunk["doc"]]
        if chunk.get("chapter") is not None:
            title = (chunk.get("chapter_title") or "").strip()
            parts.append(f"Chapter {chunk['chapter']}: {title}" if title else f"Chapter {chunk['chapter']}")
        elif chunk.get("chapter_title"):
            parts.append(chunk["chapter_title"])
        parts.extend([f"Page {chunk['page']}", chunk.get("kind", "text")])
        return f"[{' | '.join(parts)}]\n{chunk['text']}"

    @staticmethod
    def _ui_source(chunk: dict) -> dict:
        out = {k: v for k, v in chunk.items() if k not in ("cosine", "ctx")}
        out.setdefault("score", 1.0)
        return out

    def _select_chapter_chunks(self, chapter_chunks: list[dict]):
        """Put up to 6 image chunks first, then evenly spaced text chunks within ~7000 chars."""
        ordered = sorted(chapter_chunks, key=lambda c: (c.get("doc", ""), c.get("page", 0)))
        img_chunks = [c for c in ordered if c.get("kind") == "image"][:CHAPTER_MAX_IMAGES]
        txt_chunks = [c for c in ordered if c.get("kind") != "image"]

        img_chars = sum(len(self.format_source_block(i + 1, c)) + 2 for i, c in enumerate(img_chunks))
        budget = max(0, CHAPTER_CTX_LIMIT - img_chars)

        selected_txt = []
        if txt_chunks and budget > 0:
            est_len = sum(len(self.format_source_block(1, c)) + 2 for c in txt_chunks) / len(txt_chunks)
            max_txt = max(1, int(budget // max(1.0, est_len)))
            if max_txt >= len(txt_chunks):
                selected_txt = txt_chunks
            else:
                idxs = [int(round(i * (len(txt_chunks) - 1) / max(1, max_txt - 1))) for i in range(max_txt)]
                selected_txt = [txt_chunks[i] for i in dict.fromkeys(idxs)]
                while len(selected_txt) > 1 and sum(len(c["text"]) + 90 for c in selected_txt) > budget:
                    selected_txt.pop(len(selected_txt) // 2)

        selected = img_chunks + selected_txt
        ui_sources = []
        seen_pages = set()
        for c in selected:
            key = (c["doc"], c["page"])
            if key not in seen_pages:
                seen_pages.add(key)
                ui_sources.append(self._ui_source(c))
                if len(ui_sources) >= CHAPTER_MAX_SOURCES:
                    break
        return selected, ui_sources

    def _standalone(self, client, model, question, history):
        """Turn a follow-up like 'what about its cost?' into a self-contained question."""
        if not history:
            return question
        convo = "\n".join(f"{h['role']}: {h['content']}" for h in history)
        try:
            r = client.chat.completions.create(
                model=model, temperature=0, max_tokens=100,
                messages=[{"role": "user", "content":
                    f"Chat history:\n{convo}\n\nRewrite the final user question as a standalone question. "
                    f"Return only the question.\nQuestion: {question}"}],
            )
            return (r.choices[0].message.content or question).strip()
        except Exception:
            return question

    @staticmethod
    def _clean_line(line: str) -> str:
        """Strip leading Markdown list/heading markers (#, -, *) and bold/italic asterisks."""
        # Remove horizontal rules made solely of -, *, or #
        if re.match(r"^[ \t]*[-*#]{2,}[ \t]*$", line):
            return ""
        cleaned = re.sub(r"^[ \t]*(?:#+|[*-])+[ \t]*", "", line)
        cleaned = re.sub(r"\*{2,3}([^*\n]+)\*{2,3}", r"\1", cleaned)
        cleaned = re.sub(r"(?<!\w)\*([^*\n]+)\*(?!\w)", r"\1", cleaned)
        return cleaned.replace("**", "")

    @classmethod
    def _clean_stream(cls, stream):
        """Yield streamed LLM text with leading #, -, * markers stripped per line."""
        buf = ""
        for part in stream:
            if not (part.choices and part.choices[0].delta.content):
                continue
            buf += part.choices[0].delta.content
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                cleaned = cls._clean_line(line)
                if cleaned or line == "":
                    yield cleaned + "\n"
        if buf:
            cleaned = cls._clean_line(buf)
            if cleaned:
                yield cleaned

    # ---------- answering (streamed) ----------
    def ask_stream(self, question: str, history):
        if self.index.ntotal == 0:
            raise ValueError("Upload a document first.")
        client, model = self._client()
        history = history[-HISTORY_TURNS:]
        query = self._standalone(client, model, question, history)

        chapter_match = self._match_chapter(query)
        top_cosine = None

        if chapter_match:
            route = "chapter"
            kind, target = chapter_match
            if kind == "number":
                matched = [c for c in self.chunks if c.get("chapter") == target]
            else:
                ch_num, ch_title = target
                matched = [
                    c for c in self.chunks
                    if c.get("chapter") == ch_num and (c.get("chapter_title") or "").strip().lower() == ch_title.lower()
                ]

            if not matched:
                known = self._known_chapters()
                ch_list = ", ".join(
                    f"Chapter {n}: {t}" if n is not None and t else (f"Chapter {n}" if n is not None else t)
                    for n, t in known
                )
                label = f"Chapter {target}" if kind == "number" else str(target[1])
                msg = (
                    f"The uploaded documents do not have {label}. Chapters found: {ch_list}."
                    if ch_list else
                    f"The uploaded documents do not have {label} (no chapter headings were detected)."
                )
                print(
                    f"[ask] original={question!r} | rewritten={query!r} | route={route} | "
                    f"top_cosine=n/a | chunks_sent=0"
                )
                yield "sources", []
                yield "token", msg
                return

            top, ui_sources = self._select_chapter_chunks(matched)
        elif BROAD_RE.search(query):
            route = "broad"
            cands = self.retrieve(query, k=CANDIDATES_BROAD)
            top_cosine = cands[0]["cosine"] if cands else 0.0
            top = self.rerank(query, cands, top_k=TOP_K_BROAD) if cands else []
            ui_sources = [self._ui_source(c) for c in top]
        else:
            route = "normal"
            cands = self.retrieve(query, k=CANDIDATES)
            top_cosine = cands[0]["cosine"] if cands else 0.0
            min_score = float(os.getenv("MIN_SCORE", "0.1"))
            if not cands or top_cosine < min_score:  # skip the LLM entirely
                print(
                    f"[ask] original={question!r} | rewritten={query!r} | route={route} | "
                    f"top_cosine={top_cosine:.3f} | chunks_sent=0"
                )
                yield "sources", []
                yield "token", NOT_FOUND
                return
            top = self.rerank(query, cands, top_k=TOP_K)
            ui_sources = [self._ui_source(c) for c in top]

        cos_str = f"{top_cosine:.3f}" if top_cosine is not None else "n/a"
        print(
            f"[ask] original={question!r} | rewritten={query!r} | route={route} | "
            f"top_cosine={cos_str} | chunks_sent={len(top)}"
        )

        yield "sources", ui_sources
        context = "\n\n".join(self.format_source_block(n, c) for n, c in enumerate(top, 1))
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history,
                    {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]
        stream = client.chat.completions.create(model=model, temperature=0, messages=messages, stream=True)
        for token in self._clean_stream(stream):
            yield "token", token

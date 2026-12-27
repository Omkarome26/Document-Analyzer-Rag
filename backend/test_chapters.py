"""Verification tests for chapter-aware extraction, header cleaning, routing, and NOT_FOUND gating."""
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import rag_engine
from rag_engine import NOT_FOUND, RAGEngine


class _FakeCompletions:
    def __init__(self, calls):
        self.calls = calls

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("stream"):
            return iter([
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="### Overview\n- **First"))]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=" point**\n* Second "))]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="point\n1. Plain point."))]),
            ])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=kwargs["messages"][-1]["content"]))])


class _FakeClient:
    def __init__(self):
        self.calls = []
        self.chat = SimpleNamespace(completions=_FakeCompletions(self.calls))


def run_tests():
    os.environ["MIN_SCORE"] = "0.1"
    with tempfile.TemporaryDirectory() as tmpdir:
        orig_data_dir = rag_engine.DATA_DIR
        rag_engine.DATA_DIR = Path(tmpdir)
        try:
            engine = RAGEngine()
            fake_client = _FakeClient()
            engine._client = lambda: (fake_client, "mock-model")

            sample_pages = [
                (
                    1,
                    "MCA Mini Project Report | Page 1\n"
                    "ABSTRACT\n"
                    "This project builds a private local RAG document analyzer using FAISS.\n"
                    "CHAPTER 1\n"
                    "INTRODUCTION\n"
                    "1.1 Background\n"
                    "Local document analysis keeps private PDF files strictly on the user machine.\n"
                    "Department of Computer Applications - 2026",
                ),
                (
                    2,
                    "MCA Mini Project Report | Page 2\n"
                    "CHAPTER 2\n"
                    "SYSTEM DESIGN\n"
                    "2.4 Objectives of the Project\n"
                    "Provide fast local embeddings with all-MiniLM-L6-v2 and cross-encoder reranking.\n"
                    "Department of Computer Applications - 2026",
                ),
                (
                    3,
                    "MCA Mini Project Report | Page 3\n"
                    "CHAPTER 3\n"
                    "OUTPUT SCREENSHOTS\n"
                    "Figure 3.1: Upload Buffer Screen\n"
                    "Department of Computer Applications - 2026",
                ),
                (
                    4,
                    "MCA Mini Project Report | Page 4\n"
                    "Figure 3.2: Citation Card View\n"
                    "Department of Computer Applications - 2026",
                ),
            ]

            pieces, page_meta, _ = RAGEngine.parse_pages_to_pieces(sample_pages)

            # Add two fake image chunks on pages 3 and 4 using page_meta & captions
            for p_no, desc in (
                (3, "Image description: Dark-mode upload dropzone with pulsing indigo progress bar."),
                (4, "Image description: Expandable citation card showing Page 3 and relevance badge."),
            ):
                meta = page_meta[p_no]
                cap_prefix = f"Figure captions on this page: {' | '.join(meta['captions'])}."
                pieces.append({
                    "page": p_no,
                    "text": f"{cap_prefix} {desc}",
                    "kind": "image",
                    "thumb": "ZmFrZQ==",
                    "chapter": meta["chapter"],
                    "chapter_title": meta["chapter_title"],
                    "section": meta["section"],
                })

            res = engine.index_pieces(
                "sample.pdf", pieces, n_pages=4, n_images=2, size=4096,
                stats={"found": 2, "described": 2, "ocr_only": 0, "failed": 0, "skipped": []},
            )
            assert res["images_described"] == 2 and res["images_failed"] == 0

            # 1. Verify repeated headers and footers were removed
            for c in engine.chunks:
                assert "MCA Mini Project Report" not in c["text"], f"Header leaked: {c['text']}"
                assert "Department of Computer Applications" not in c["text"], f"Footer leaked: {c['text']}"
                assert "ctx" in c and c["ctx"].startswith("sample.pdf | ")

            # 2. Verify chapter & section detection
            abstract_chunks = [c for c in engine.chunks if c["chapter"] is None]
            ch1_chunks = [c for c in engine.chunks if c["chapter"] == 1]
            ch2_chunks = [c for c in engine.chunks if c["chapter"] == 2]
            ch3_chunks = [c for c in engine.chunks if c["chapter"] == 3]

            assert abstract_chunks and abstract_chunks[0]["chapter_title"] == "Abstract"
            assert ch1_chunks and ch1_chunks[0]["chapter_title"] == "INTRODUCTION"
            assert any(c["section"] == "1.1 Background" for c in ch1_chunks)
            assert ch2_chunks and ch2_chunks[0]["chapter_title"] == "SYSTEM DESIGN"
            assert any(c["section"] == "2.4 Objectives of the Project" for c in ch2_chunks)
            assert len([c for c in ch3_chunks if c["kind"] == "image"]) == 2
            assert len([c for c in ch3_chunks if c["kind"] == "text"]) >= 2

            # 3. Verify "explain chapter 3" chapter route returns both image chunks and captions
            fake_client.calls.clear()
            events = list(engine.ask_stream("explain chapter 3", []))
            sources = next(v for k, v in events if k == "sources")
            streamed_text = "".join(v for k, v in events if k == "token")
            for ln in streamed_text.splitlines():
                assert not ln.lstrip().startswith(("#", "-", "*")), f"Markdown prefix leaked: {ln!r}"
            assert "**" not in streamed_text
            assert len([s for s in sources if s["kind"] == "image"]) == 2, f"Expected 2 image sources, got {sources}"
            llm_ctx = fake_client.calls[-1]["messages"][-1]["content"]
            assert "Figure 3.1: Upload Buffer Screen" in llm_ctx
            assert "Figure 3.2: Citation Card View" in llm_ctx
            assert "Chapter 3: OUTPUT SCREENSHOTS" in llm_ctx
            assert "Dark-mode upload dropzone" in llm_ctx
            assert "Expandable citation card" in llm_ctx

            # 4. Verify missing chapter lists known chapters
            missing_events = list(engine.ask_stream("explain chapter 9", []))
            missing_text = "".join(v for k, v in missing_events if k == "token")
            assert "Chapter 1: INTRODUCTION" in missing_text
            assert "Chapter 3: OUTPUT SCREENSHOTS" in missing_text

            # 5. Verify unrelated query still reaches NOT_FOUND without calling LLM
            calls_before = len(fake_client.calls)
            nf_events = list(engine.ask_stream("who won the 2011 cricket world cup", []))
            nf_sources = next(v for k, v in nf_events if k == "sources")
            nf_text = "".join(v for k, v in nf_events if k == "token")
            assert nf_sources == []
            assert nf_text == NOT_FOUND, f"Expected NOT_FOUND, got {nf_text!r}"
            assert len(fake_client.calls) == calls_before

            # 6. Verify legacy index lacking 'ctx' is discarded on load
            legacy_store = Path(tmpdir) / "store.json"
            legacy_store.write_text(json.dumps({
                "chunks": [{"doc": "old.pdf", "page": 1, "text": "legacy"}],
                "documents": {"old.pdf": {"pages": 1, "chunks": 1, "size": 10}},
            }), encoding="utf-8")
            engine._load()
            assert engine.chunks == [] and engine.documents == {}

            print("ALL CHAPTER TESTS PASSED")
        finally:
            rag_engine.DATA_DIR = orig_data_dir


if __name__ == "__main__":
    run_tests()

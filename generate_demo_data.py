"""Generate genuine example Q&A output for the static demo page (docs/index.html).

Runs the real ingest -> retrieve -> ask pipeline against the bundled sample
documents, using the deterministic offline FakeEmbeddings/FakeChatModel test
doubles (see rag/fake_backend.py) instead of a real OpenAI call. This is a
demo of the plumbing working end-to-end, not a benchmark of real answer
quality — the docs page says so explicitly. No API key, no cost.
"""

import json
import shutil
import tempfile
from pathlib import Path

from rag.fake_backend import FakeChatModel, FakeEmbeddings
from rag.ingest import get_vectorstore, ingest_files
from rag.qa import ask

ROOT = Path(__file__).resolve().parent
SAMPLE_DOCS = [ROOT / "data" / "sample_docs" / "company_handbook.md", ROOT / "data" / "sample_docs" / "product_faq.md"]

QUESTIONS = [
    "How many vacation days do employees get?",
    "What is the refund policy?",
    "What's the CEO's favorite color?",  # deliberately not covered by the docs
]


def main() -> None:
    # Managed manually (rather than tempfile.TemporaryDirectory) because
    # Chroma's SQLite file handles aren't always released by the time
    # cleanup runs, which raises a PermissionError on Windows.
    tmp_dir = Path(tempfile.mkdtemp())
    try:
        persist_dir = tmp_dir / "chroma_store"
        # These sample docs are short: use smaller chunks so each policy/FAQ
        # section becomes its own chunk instead of several merging together.
        ingest_files(
            SAMPLE_DOCS,
            embeddings=FakeEmbeddings(),
            persist_directory=persist_dir,
            chunk_size=200,
            chunk_overlap=20,
        )
        store = get_vectorstore(embeddings=FakeEmbeddings(), persist_directory=persist_dir)

        qa_pairs = []
        for question in QUESTIONS:
            answer = ask(question, vectorstore=store, llm=FakeChatModel())
            qa_pairs.append(
                {
                    "question": question,
                    "answer": answer.text,
                    "sources": answer.sources,
                    "found": answer.found,
                }
            )

        output = {
            "documents": [p.name for p in SAMPLE_DOCS],
            "qa_pairs": qa_pairs,
        }
        out_path = ROOT / "docs" / "demo_data.json"
        out_path.parent.mkdir(exist_ok=True)
        out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(f"Wrote {out_path} with {len(qa_pairs)} Q&A pairs")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()

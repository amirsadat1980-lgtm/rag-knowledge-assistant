"""End-to-end tests for ingest -> retrieve -> ask, using the deterministic
FakeEmbeddings/FakeChatModel test doubles from rag/fake_backend.py.

No API key, no network access, no cost. This exercises the real
ingest_files(), retrieve(), and ask() code paths — not reimplementations
of them — by injecting fakes instead of the real OpenAI-backed objects.
"""

from pathlib import Path

from rag.fake_backend import FakeChatModel, FakeEmbeddings
from rag.ingest import get_vectorstore, ingest_files
from rag.qa import ask, knowledge_base_is_empty, retrieve


def _write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def test_knowledge_base_is_empty_before_ingest(tmp_path):
    persist_dir = tmp_path / "chroma_store"
    assert knowledge_base_is_empty(persist_directory=persist_dir)


def test_ingest_then_retrieve_finds_the_right_source(tmp_path):
    persist_dir = tmp_path / "chroma_store"
    doc_a = _write(tmp_path, "vacation.md", "Employees get 20 vacation days per year.")
    doc_b = _write(tmp_path, "refunds.md", "Refunds are available within 14 days of purchase.")

    ingest_files([doc_a, doc_b], embeddings=FakeEmbeddings(), persist_directory=persist_dir)

    store = get_vectorstore(embeddings=FakeEmbeddings(), persist_directory=persist_dir)
    results = retrieve("How many vacation days do employees get?", vectorstore=store, k=1)

    assert results
    assert results[0]["source"] == "vacation.md"


def test_ask_answers_from_matching_context_with_correct_source(tmp_path):
    persist_dir = tmp_path / "chroma_store"
    doc = _write(tmp_path, "vacation.md", "Employees get 20 vacation days per year.")
    ingest_files([doc], embeddings=FakeEmbeddings(), persist_directory=persist_dir)

    store = get_vectorstore(embeddings=FakeEmbeddings(), persist_directory=persist_dir)
    answer = ask(
        "How many vacation days do employees get?",
        vectorstore=store,
        llm=FakeChatModel(),
    )

    assert answer.found
    assert "vacation.md" in answer.sources
    assert "vacation" in answer.text.lower()


def test_ask_on_empty_knowledge_base_short_circuits_without_needing_llm(tmp_path):
    persist_dir = tmp_path / "chroma_store"
    answer = ask("Anything?", persist_directory=persist_dir)
    assert not answer.found
    assert "empty" in answer.text.lower()


def test_ask_says_not_found_when_question_is_unrelated_to_the_documents(tmp_path):
    persist_dir = tmp_path / "chroma_store"
    doc = _write(tmp_path, "vacation.md", "Employees get 20 vacation days per year.")
    ingest_files([doc], embeddings=FakeEmbeddings(), persist_directory=persist_dir)

    store = get_vectorstore(embeddings=FakeEmbeddings(), persist_directory=persist_dir)
    answer = ask(
        "What is the airspeed velocity of an unladen swallow?",
        vectorstore=store,
        llm=FakeChatModel(),
    )

    assert not answer.found
    assert answer.sources == []

"""Tests for the offline parts of ingestion: reading files and chunking text.

None of these require an OpenAI API key or network access.
"""

from pathlib import Path

import pytest

from rag.ingest import load_document_text, split_into_chunks, SUPPORTED_EXTENSIONS


def test_split_into_chunks_empty_text_returns_no_chunks():
    assert split_into_chunks("", source_name="empty.txt") == []
    assert split_into_chunks("   \n  ", source_name="empty.txt") == []


def test_split_into_chunks_short_text_is_a_single_chunk():
    text = "This is a short document with only one sentence."
    chunks = split_into_chunks(text, source_name="short.txt", chunk_size=800, chunk_overlap=120)
    assert len(chunks) == 1
    assert chunks[0]["text"] == text
    assert chunks[0]["source"] == "short.txt"


def test_split_into_chunks_long_text_produces_multiple_chunks_within_size():
    paragraph = "Sentence number {n} of the document. "
    text = "\n\n".join(paragraph.format(n=i) * 5 for i in range(30))
    chunks = split_into_chunks(text, source_name="long.txt", chunk_size=200, chunk_overlap=40)

    assert len(chunks) > 1
    assert all(chunk["source"] == "long.txt" for chunk in chunks)
    # The splitter respects boundaries, so chunks can slightly exceed
    # chunk_size, but should never balloon to multiples of it.
    assert all(len(chunk["text"]) <= 200 * 1.5 for chunk in chunks)


def test_split_into_chunks_tags_every_chunk_with_the_given_source():
    text = "Paragraph one.\n\nParagraph two.\n\nParagraph three."
    chunks = split_into_chunks(text, source_name="doc.md", chunk_size=20, chunk_overlap=0)
    assert len(chunks) >= 2
    assert {c["source"] for c in chunks} == {"doc.md"}


def test_load_document_text_reads_txt_file(tmp_path):
    path = tmp_path / "note.txt"
    path.write_text("hello knowledge base", encoding="utf-8")
    assert load_document_text(path) == "hello knowledge base"


def test_load_document_text_reads_md_file(tmp_path):
    path = tmp_path / "note.md"
    path.write_text("# Title\n\nSome content.", encoding="utf-8")
    assert load_document_text(path) == "# Title\n\nSome content."


def test_load_document_text_rejects_unsupported_extension(tmp_path):
    path = tmp_path / "note.docx"
    path.write_text("not really a docx", encoding="utf-8")
    with pytest.raises(ValueError):
        load_document_text(path)


def test_supported_extensions_matches_documented_types():
    assert SUPPORTED_EXTENSIONS == {".txt", ".md", ".pdf"}

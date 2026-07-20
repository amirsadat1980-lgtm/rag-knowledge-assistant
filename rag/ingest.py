"""Document loading, chunking, and vector store ingestion.

Loading and chunking (`load_document_text`, `split_into_chunks`) are plain
text-processing functions with no network or API-key dependency, so they can
be unit-tested offline. Only `ingest_files` (which calls OpenAI to create
embeddings) needs a real API key.
"""

from __future__ import annotations

from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def safe_filename(name: str) -> str:
    """Reduce a client-supplied filename to a bare basename safe to join onto
    a trusted directory.

    Client-supplied filenames (e.g. from a file upload) must never be
    trusted as path components — a name like "../../evil.txt" would
    otherwise let the caller write outside the intended directory.
    `Path(name).name` strips any directory components, but ".."/"."
    themselves pass through unchanged, so those are rejected explicitly.
    Raises ValueError for any name that doesn't reduce to a normal filename.
    """
    candidate = Path(name).name
    if not candidate or candidate in {".", ".."}:
        raise ValueError(f"Refusing to use unsafe filename: {name!r}")
    return candidate


def load_document_text(path: Path) -> str:
    """Read a document's raw text, based on its file extension."""
    suffix = path.suffix.lower()

    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    raise ValueError(
        f"Unsupported file type '{suffix}'. Supported types: {sorted(SUPPORTED_EXTENSIONS)}"
    )


def split_into_chunks(
    text: str,
    source_name: str,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[dict]:
    """Split text into overlapping chunks, each tagged with its source filename."""
    if not text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    pieces = splitter.split_text(text)
    return [{"text": piece, "source": source_name} for piece in pieces]


def get_embeddings():
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=config.OPENAI_EMBEDDING_MODEL,
        api_key=config.get_openai_api_key(),
    )


def get_vectorstore(embeddings=None, persist_directory: Path | None = None):
    """Open (or create) the persisted Chroma store.

    `embeddings` and `persist_directory` are overridable so tests can pass
    in a deterministic, offline FakeEmbeddings (see rag/fake_backend.py)
    and a throwaway temp directory instead of the real OpenAI embeddings
    and the real chroma_store/. Normal app usage never needs to pass these.
    """
    from langchain_chroma import Chroma

    persist_directory = persist_directory or config.CHROMA_DIR
    persist_directory.mkdir(parents=True, exist_ok=True)
    return Chroma(
        persist_directory=str(persist_directory),
        embedding_function=embeddings or get_embeddings(),
    )


def ingest_files(
    paths: list[Path],
    embeddings=None,
    persist_directory: Path | None = None,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> int:
    """Load, chunk, embed, and add the given files to the vector store.

    Returns the number of chunks added. Requires OPENAI_API_KEY to be set,
    unless `embeddings` is provided explicitly (e.g. for offline testing).
    `chunk_size`/`chunk_overlap` default to the configured values but can be
    overridden per call — useful for short documents where the default
    800-character chunks would merge several unrelated sections together.
    """
    texts: list[str] = []
    metadatas: list[dict] = []

    for path in paths:
        text = load_document_text(path)
        for chunk in split_into_chunks(text, source_name=path.name, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            texts.append(chunk["text"])
            metadatas.append({"source": chunk["source"]})

    if not texts:
        return 0

    store = get_vectorstore(embeddings=embeddings, persist_directory=persist_directory)
    store.add_texts(texts=texts, metadatas=metadatas)
    return len(texts)


def reset_vectorstore(persist_directory: Path | None = None) -> None:
    """Delete all indexed documents (used by the "clear knowledge base" action)."""
    import shutil

    persist_directory = persist_directory or config.CHROMA_DIR
    if persist_directory.exists():
        shutil.rmtree(persist_directory)

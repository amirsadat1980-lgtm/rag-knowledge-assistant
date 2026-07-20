"""Question answering: retrieve relevant chunks, then ask the model to answer
strictly from that context.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import config
from .ingest import get_vectorstore
from .prompts import NOT_FOUND_PHRASE, SYSTEM_PROMPT, build_user_prompt


@dataclass
class Answer:
    text: str
    sources: list[str]
    found: bool


def knowledge_base_is_empty(persist_directory: Path | None = None) -> bool:
    """True if there is no persisted vector store yet (nothing has been ingested)."""
    persist_directory = persist_directory or config.CHROMA_DIR
    return not (persist_directory.exists() and any(persist_directory.iterdir()))


def retrieve(
    question: str,
    k: int = config.RETRIEVAL_K,
    vectorstore=None,
    embeddings=None,
    persist_directory: Path | None = None,
) -> list[dict]:
    """Return the top-k most relevant chunks for a question, each with its source.

    Pass `vectorstore` directly (e.g. one built with FakeEmbeddings) to
    retrieve without any API key — used by the offline test suite.
    """
    store = vectorstore or get_vectorstore(embeddings=embeddings, persist_directory=persist_directory)
    results = store.similarity_search(question, k=k)
    return [{"text": doc.page_content, "source": doc.metadata.get("source", "unknown")} for doc in results]


def _call_chat_model(llm, question: str, chunks: list[str]):
    user_prompt = build_user_prompt(question, chunks)
    return llm.invoke(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
    )


def ask(
    question: str,
    k: int = config.RETRIEVAL_K,
    vectorstore=None,
    llm=None,
    persist_directory: Path | None = None,
) -> Answer:
    """Answer a question using only retrieved document context.

    Returns an Answer with the response text, the list of unique source
    filenames actually used, and whether an answer was found at all.

    Pass `vectorstore` and `llm` directly to run fully offline (see
    tests/test_retrieval_offline.py) — normal app usage leaves both as
    None and uses the real OpenAI-backed store and chat model.
    """
    if vectorstore is None and knowledge_base_is_empty(persist_directory):
        return Answer(
            text="The knowledge base is empty. Add some documents first.",
            sources=[],
            found=False,
        )

    chunks = retrieve(question, k=k, vectorstore=vectorstore, persist_directory=persist_directory)
    if not chunks:
        return Answer(text=NOT_FOUND_PHRASE, sources=[], found=False)

    if llm is None:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=config.OPENAI_CHAT_MODEL,
            api_key=config.get_openai_api_key(),
            temperature=0,
        )

    response = _call_chat_model(llm, question, [c["text"] for c in chunks])
    answer_text = (response.content or "").strip()
    found = NOT_FOUND_PHRASE not in answer_text

    sources = sorted({c["source"] for c in chunks}) if found else []
    return Answer(text=answer_text, sources=sources, found=found)


def friendly_error_message(exc: Exception) -> str:
    """Turn a raw OpenAI/network exception into guidance a user can act on,
    without ever needing to see a stack trace."""
    name = type(exc).__name__
    message = str(exc)

    if "AuthenticationError" in name or "401" in message:
        return (
            "OpenAI rejected the API key in your .env file (401 Unauthorized). "
            "Double-check OPENAI_API_KEY — it should start with 'sk-', with no "
            "quotes or extra spaces, and match what's shown on "
            "https://platform.openai.com/api-keys."
        )
    if "RateLimitError" in name or "insufficient_quota" in message or "429" in message:
        return (
            "OpenAI rejected the request due to quota/billing (429). This is an "
            "account-level issue, not a bug in this app — check your plan and "
            "billing status at https://platform.openai.com/account/billing."
        )
    if "APIConnectionError" in name or "Connection" in name:
        return "Couldn't reach the OpenAI API — check your internet connection and try again."

    return f"OpenAI request failed ({name}): {message}"

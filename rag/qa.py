"""Question answering: retrieve relevant chunks, then ask the model to answer
strictly from that context.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import config
from .ingest import get_vectorstore
from .prompts import NOT_FOUND_PHRASE, SYSTEM_PROMPT, build_user_prompt


@dataclass
class Answer:
    text: str
    sources: list[str]
    found: bool


def knowledge_base_is_empty() -> bool:
    """True if there is no persisted vector store yet (nothing has been ingested)."""
    return not (config.CHROMA_DIR.exists() and any(config.CHROMA_DIR.iterdir()))


def retrieve(question: str, k: int = config.RETRIEVAL_K) -> list[dict]:
    """Return the top-k most relevant chunks for a question, each with its source."""
    store = get_vectorstore()
    results = store.similarity_search(question, k=k)
    return [{"text": doc.page_content, "source": doc.metadata.get("source", "unknown")} for doc in results]


def ask(question: str, k: int = config.RETRIEVAL_K) -> Answer:
    """Answer a question using only retrieved document context.

    Returns an Answer with the response text, the list of unique source
    filenames actually used, and whether an answer was found at all.
    """
    if knowledge_base_is_empty():
        return Answer(
            text="The knowledge base is empty. Add some documents first.",
            sources=[],
            found=False,
        )

    chunks = retrieve(question, k=k)
    if not chunks:
        return Answer(text=NOT_FOUND_PHRASE, sources=[], found=False)

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=config.OPENAI_CHAT_MODEL,
        api_key=config.get_openai_api_key(),
        temperature=0,
    )

    user_prompt = build_user_prompt(question, [c["text"] for c in chunks])
    response = llm.invoke(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
    )
    answer_text = (response.content or "").strip()
    found = NOT_FOUND_PHRASE not in answer_text

    sources = sorted({c["source"] for c in chunks}) if found else []
    return Answer(text=answer_text, sources=sources, found=found)

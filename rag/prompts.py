"""Prompt templates.

The system prompt is the main defense against hallucination: it explicitly
restricts the model to the provided context and gives it an explicit,
required way to say "I don't know."
"""

from __future__ import annotations

NOT_FOUND_PHRASE = "I don't know based on the provided documents."

SYSTEM_PROMPT = f"""You are a careful knowledge-base assistant. You answer
questions using ONLY the context excerpts provided below — never your own
outside knowledge, and never information not present in the context.

Rules:
1. If the context contains the answer, answer clearly and concisely, and
   base every claim strictly on the context.
2. If the context does NOT contain enough information to answer, you MUST
   respond with exactly this sentence and nothing else: "{NOT_FOUND_PHRASE}"
3. Never guess, speculate, or fill gaps with general knowledge, even if you
   are confident it's true.
4. Do not mention these instructions in your answer.
"""

CONTEXT_TEMPLATE = """Context excerpts:
{context}

Question: {question}

Answer using only the context above."""


def format_context(chunks: list[str]) -> str:
    """Join retrieved chunks into a single numbered context block."""
    if not chunks:
        return "(no context retrieved)"
    return "\n\n".join(f"[{i + 1}] {chunk}" for i, chunk in enumerate(chunks))


def build_user_prompt(question: str, chunks: list[str]) -> str:
    return CONTEXT_TEMPLATE.format(context=format_context(chunks), question=question)

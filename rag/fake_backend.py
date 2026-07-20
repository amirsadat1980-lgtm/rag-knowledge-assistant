"""Deterministic, offline test doubles for the embeddings and chat model.

Used only by the test suite (see tests/test_retrieval_offline.py) so the
full ingest -> retrieve -> ask pipeline can be exercised end-to-end without
any API key, network access, or cost. These are not meant to produce good
answers — they're a simple, honest simulation for verifying the *plumbing*
works, not a benchmark of answer quality.
"""

from __future__ import annotations

import hashlib
import re

from .prompts import NOT_FOUND_PHRASE

_WORD_RE = re.compile(r"[a-z0-9]+")
_VECTOR_DIM = 64

# Common words (and stray 1-2 letter tokens, e.g. the "s" left over from a
# possessive like "CEO's") excluded from word-overlap matching in
# FakeChatModel. Without this, a question sharing only stopwords with a
# chunk ("what's the CEO's favorite color?" overlaps with almost any
# English sentence via "the") would be treated as a real match — exactly
# the false-positive behavior the real prompt is designed to avoid.
_STOPWORDS = frozenset(
    """
    a an the is are was were be been being this that these those it its
    of in on at to for with without into onto from as by not no do does
    did done have has had having will would can could should may might
    must shall than then so and or but if what who whom which how when
    where why s
    """.split()
)


def _meaningful_words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS and len(w) > 2}


def _hashed_bow_vector(text: str) -> list[float]:
    """A crude 'bag of hashed words' vector: each word votes for one of
    _VECTOR_DIM buckets. Documents sharing more words end up with more
    similar vectors — enough signal for a test double, not a real model."""
    vector = [0.0] * _VECTOR_DIM
    words = _WORD_RE.findall(text.lower())
    if not words:
        return vector
    for word in words:
        bucket = int(hashlib.sha256(word.encode()).hexdigest(), 16) % _VECTOR_DIM
        vector[bucket] += 1.0
    norm = sum(v * v for v in vector) ** 0.5
    if norm > 0:
        vector = [v / norm for v in vector]
    return vector


class FakeEmbeddings:
    """Deterministic stand-in for OpenAIEmbeddings. No API key, no network."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_hashed_bow_vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return _hashed_bow_vector(text)


class FakeChatModel:
    """Deterministic stand-in for ChatOpenAI.

    Returns the first retrieved context chunk that shares a word with the
    question, or the standard NOT_FOUND_PHRASE if none do — enough to
    exercise the real ask()/prompt-building code path in tests.
    """

    def invoke(self, messages: list[dict]):
        user_content = messages[-1]["content"]

        # Pull out just the question line, not the whole prompt — the
        # prompt also contains the context chunks themselves, so comparing
        # against the whole blob would make every chunk trivially overlap
        # with itself.
        question_match = re.search(r"^Question:\s*(.+)$", user_content, re.MULTILINE)
        question_text = question_match.group(1) if question_match else ""
        question_words = _meaningful_words(question_text)

        # Chunks are joined by format_context() as "[1] ...\n\n[2] ...", and
        # a single chunk's own text can itself span multiple lines (e.g. a
        # markdown heading followed by a body paragraph). Splitting on
        # individual lines would silently drop everything after a chunk's
        # first line, so find each "[n] ... " chunk body directly instead —
        # bounded by the next "[n]" marker, the "Question:" line, or the
        # end of the string (whichever comes first).
        best_chunk = None
        best_overlap = 0
        for match in re.finditer(
            r"\[\d+\]\s*(.*?)(?=\n\n\[\d+\]|\n\nQuestion:|\Z)", user_content, re.DOTALL
        ):
            chunk_text = match.group(1)
            chunk_words = _meaningful_words(chunk_text)
            overlap = len(question_words & chunk_words)
            if overlap > best_overlap:
                best_overlap = overlap
                best_chunk = chunk_text.strip()

        text = best_chunk if best_chunk else NOT_FOUND_PHRASE
        return _FakeResponse(text)


class _FakeResponse:
    def __init__(self, content: str) -> None:
        self.content = content

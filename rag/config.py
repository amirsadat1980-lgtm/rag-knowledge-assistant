"""Configuration and environment loading.

Reads a local .env file (via python-dotenv) if present, then falls back to
whatever is already in the process environment. Nothing here requires an
API key to import — the key is only checked at the point it's actually used,
so offline parts of the app (like document chunking) work without one.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = ROOT_DIR / "chroma_store"

OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "4"))


def get_openai_api_key() -> str:
    """Return the OpenAI API key, or raise a clear error if it's missing.

    Only called at the point an OpenAI call is actually made, so importing
    this module (or running the offline chunking logic) never requires a key.
    """
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your "
            "own key, or set the OPENAI_API_KEY environment variable."
        )
    return key

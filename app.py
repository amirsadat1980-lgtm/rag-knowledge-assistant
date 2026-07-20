"""RAG Knowledge Assistant — Streamlit app.

Upload documents in the sidebar, add them to the knowledge base, then ask
questions in the main panel. Answers are grounded only in the documents
you've added, with sources shown underneath each answer.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from rag import config
from rag.ingest import ingest_files, reset_vectorstore, safe_filename, SUPPORTED_EXTENSIONS
from rag.qa import ask, friendly_error_message, knowledge_base_is_empty

st.set_page_config(page_title="RAG Knowledge Assistant", page_icon="📚", layout="centered")

st.title("📚 RAG Knowledge Assistant")
st.caption(
    "Ask questions about your own documents. Answers are grounded only in what "
    "you've uploaded — if it's not in there, the assistant says so."
)

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Knowledge base")

    uploaded_files = st.file_uploader(
        "Add documents",
        type=[ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
    )

    if st.button("Add to knowledge base", disabled=not uploaded_files):
        with st.spinner("Reading, splitting, and indexing documents..."):
            with tempfile.TemporaryDirectory() as tmp_dir:
                try:
                    saved_paths = []
                    for uploaded in uploaded_files:
                        # Never trust a client-supplied filename as a path
                        # component — see rag.ingest.safe_filename.
                        tmp_path = Path(tmp_dir) / safe_filename(uploaded.name)
                        tmp_path.write_bytes(uploaded.getvalue())
                        saved_paths.append(tmp_path)

                    chunk_count = ingest_files(saved_paths)
                    st.success(f"Indexed {chunk_count} chunks from {len(saved_paths)} file(s).")
                except (RuntimeError, ValueError) as exc:
                    st.error(str(exc))
                except Exception as exc:  # OpenAI/network errors during embedding
                    st.error(friendly_error_message(exc))

    st.divider()

    if "confirm_clear" not in st.session_state:
        st.session_state.confirm_clear = False

    if not st.session_state.confirm_clear:
        if st.button("Clear knowledge base"):
            st.session_state.confirm_clear = True
    else:
        st.warning("This permanently deletes every indexed document. This can't be undone.")
        col1, col2 = st.columns(2)
        if col1.button("Yes, clear it", type="primary"):
            reset_vectorstore()
            st.session_state.history = []
            st.session_state.confirm_clear = False
            st.success("Knowledge base cleared.")
        if col2.button("Cancel"):
            st.session_state.confirm_clear = False

    st.divider()
    st.caption(
        "Supported file types: " + ", ".join(sorted(SUPPORTED_EXTENSIONS))
    )

question = st.chat_input("Ask a question about your documents...")

if question:
    if knowledge_base_is_empty():
        st.session_state.history.append(
            {"question": question, "answer": "The knowledge base is empty. Add some documents first.", "sources": []}
        )
    else:
        with st.spinner("Thinking..."):
            try:
                result = ask(question)
                st.session_state.history.append(
                    {"question": question, "answer": result.text, "sources": result.sources}
                )
            except RuntimeError as exc:
                st.session_state.history.append({"question": question, "answer": f"⚠️ {exc}", "sources": []})
            except Exception as exc:  # OpenAI/network errors during retrieval or generation
                st.session_state.history.append(
                    {"question": question, "answer": f"⚠️ {friendly_error_message(exc)}", "sources": []}
                )

for turn in reversed(st.session_state.history):
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        if turn["sources"]:
            st.caption("Sources: " + ", ".join(turn["sources"]))

# RAG Knowledge Assistant

A retrieval-augmented question-answering assistant over your own documents.
Upload files, they get split and indexed in a local vector database, and
questions are answered strictly from the retrieved content — with the
source document named for every answer, and an explicit "I don't know" when
the documents don't cover the question.

Built by Amir Sadat as a hands-on RAG (retrieval-augmented generation)
project: real document ingestion, real vector search, and prompt design
specifically aimed at reducing hallucination rather than just wiring an API
call to a chat window.

## How it works

1. **Upload** — add `.txt`, `.md`, or `.pdf` files through the sidebar.
2. **Split** — each document is broken into overlapping ~800-character
   chunks ([`rag/ingest.py`](rag/ingest.py)), so retrieval can find the
   specific passage relevant to a question rather than a whole document.
3. **Index** — each chunk is embedded (via the OpenAI embeddings API) and
   stored in [Chroma](https://www.trychroma.com/), a local, file-based
   vector database — no external database server to run.
4. **Ask** — a question is embedded the same way, Chroma retrieves the
   most similar chunks, and those chunks (and only those chunks) are placed
   into a prompt sent to the OpenAI chat API.
5. **Answer** — the model is instructed to answer only from the provided
   context and to say a specific, fixed phrase if the answer isn't in
   there. The source filename(s) of the chunks actually used are shown
   under the answer.

See [`rag/prompts.py`](rag/prompts.py) for the exact system prompt used to
keep answers grounded.

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/amirsadat1980-lgtm/rag-knowledge-assistant.git
cd rag-knowledge-assistant
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
pip install -r requirements-dev.txt   # only needed to run the test suite
```

### 2. Set your OpenAI API key

```bash
cp .env.example .env
```

Then open `.env` and add your own key:

```
OPENAI_API_KEY=sk-...your-real-key...
```

**`.env` is git-ignored and is never read by anything except your own local
machine.** Never commit it, paste it into an issue, or put it in a
screenshot. `.env.example` (which *is* committed) contains no real key —
just a placeholder and the variable names the app expects.

### Environment variables

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `OPENAI_API_KEY` | Yes | — | Your OpenAI API key. |
| `OPENAI_CHAT_MODEL` | No | `gpt-4o-mini` | Chat model used to generate answers. |
| `OPENAI_EMBEDDING_MODEL` | No | `text-embedding-3-small` | Model used to embed chunks and questions. |
| `CHUNK_SIZE` | No | `800` | Target characters per chunk. |
| `CHUNK_OVERLAP` | No | `120` | Overlap between consecutive chunks. |
| `RETRIEVAL_K` | No | `4` | Number of chunks retrieved per question. |

### 3. Run the app

```bash
streamlit run app.py
```

This opens the app in your browser (usually `http://localhost:8501`).

## Example usage

1. In the sidebar, upload the two sample files from
   [`data/sample_docs/`](data/sample_docs/) (a fictional company handbook
   and product FAQ) and click **Add to knowledge base**.
2. Ask: *"How many vacation days do employees get?"*
   → Answered from `company_handbook.md`, with that file named as the source.
3. Ask: *"What's the refund window?"*
   → Answered from `product_faq.md`.
4. Ask something the documents don't cover, e.g. *"What's the CEO's
   favorite color?"*
   → The assistant responds: *"I don't know based on the provided
   documents."* — instead of guessing.

## Running the tests

```bash
python -m pytest -v
```

The test suite covers document loading and chunking — the parts of the
pipeline that don't require an API key or network access. End-to-end
retrieval and answering (which do call the OpenAI API) are exercised
manually via the app once you've added your own key.

## Project structure

```
app.py                       # Streamlit UI: upload, ingest, chat
rag/
  config.py                    # env var loading, model/chunking settings
  prompts.py                    # the anti-hallucination system prompt
  ingest.py                      # load documents, chunk text, embed + store in Chroma
  qa.py                           # retrieve chunks, build prompt, get answer + sources
data/sample_docs/              # fictional sample documents for the example above
chroma_store/                  # generated locally on first ingest — git-ignored
tests/
  test_ingest.py                 # chunking + file-loading tests (no API key needed)
  test_prompts.py                 # prompt-formatting tests (no API key needed)
```

## Known limitations

- Retrieval is similarity-based (top-*k* nearest chunks); it doesn't
  re-rank or cross-check retrieved passages against each other.
- Answer quality depends on chunk boundaries — a fact split across two
  chunks may not be retrieved together.
- This is a single-user, local tool: the vector store is a folder on disk,
  not a shared or multi-tenant database.

## License

MIT — see [LICENSE](LICENSE).

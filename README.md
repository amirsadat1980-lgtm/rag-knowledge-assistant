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

**21 tests, all offline — no API key or network access needed for any of
them.** This includes a full ingest → retrieve → ask pipeline test
([`tests/test_retrieval_offline.py`](tests/test_retrieval_offline.py))
that exercises the real production code, with a deterministic
`FakeEmbeddings`/`FakeChatModel` pair
([`rag/fake_backend.py`](rag/fake_backend.py)) standing in for the real
OpenAI calls. The fakes are a plumbing check, not a benchmark of answer
quality — they confirm that ingestion, retrieval, source attribution, and
the "not found in the documents" path all wire together correctly.

**Current status:** the offline pipeline above is fully tested and
passing. A real end-to-end run against the live OpenAI API has not yet
completed successfully in this environment — the last attempt hit an
account-level quota error (see Troubleshooting below), not a code defect.
This section will be updated once a real run succeeds.

## Troubleshooting

Problems actually hit while building this, and how they were resolved:

**`ImportError: DLL load failed` / `chromadb_rust_bindings`**
On Windows, newer `chromadb` versions ship a Rust extension that needs the
Microsoft Visual C++ Redistributable. Install it from
[the official Microsoft page](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
(the x64 "2015-2022" package) and retry — no code or dependency change
needed.

**`openai.AuthenticationError: Incorrect API key provided`**
The value in `.env` isn't a real OpenAI key. A real key always starts
with `sk-`. Double check for stray quotes, extra spaces, or accidentally
pasting the wrong value — this app never prints or logs the key, so you
have to verify it directly in the file.

**`openai.RateLimitError: insufficient_quota`**
This means the key is valid but the account it belongs to has no
available quota — check your plan and billing status at
https://platform.openai.com/account/billing. It's an account issue, not
an app bug. The app surfaces this as a plain-English message (see
`rag/qa.py`'s `friendly_error_message`) instead of a raw traceback.

## Project structure

```
app.py                       # Streamlit UI: upload, ingest, chat
rag/
  config.py                    # env var loading, model/chunking settings
  prompts.py                    # the anti-hallucination system prompt
  ingest.py                      # load documents, chunk text, embed + store in Chroma
  qa.py                           # retrieve chunks, build prompt, get answer + sources;
                                  # friendly_error_message() turns raw API errors into
                                  # plain-English guidance
  fake_backend.py                  # deterministic offline test doubles (no API key needed)
data/sample_docs/              # fictional sample documents for the example above
chroma_store/                  # generated locally on first ingest — git-ignored
tests/
  test_ingest.py                 # chunking + file-loading tests
  test_prompts.py                 # prompt-formatting tests
  test_retrieval_offline.py         # full ingest -> retrieve -> ask pipeline, offline
  test_error_messages.py              # friendly_error_message() coverage
```

## Known limitations

- Retrieval is similarity-based (top-*k* nearest chunks); it doesn't
  re-rank or cross-check retrieved passages against each other.
- Answer quality depends on chunk boundaries — a fact split across two
  chunks may not be retrieved together.
- This is a single-user, local tool: the vector store is a folder on disk,
  not a shared or multi-tenant database.
- Live OpenAI-backed usage hasn't had a completed successful run in this
  environment yet (see Troubleshooting) — the offline test suite is
  currently the only verified proof the pipeline works end-to-end.

## License

MIT — see [LICENSE](LICENSE).

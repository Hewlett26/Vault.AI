<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="backend/Vault.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/vault-logo-light.png">
    <img src="docs/vault-logo-light.png" alt="Vault.AI" width="340">
  </picture>
</p>

<h3 align="center">Local-first AI specialists for your documents</h3>

<p align="center">
  Build focused AI assistants, point them at your own files, and get answers that cite the passages they used.<br>
  Documents and search stay on your machine. Use Ollama for a completely local stack, or bring a cloud key when you want more speed.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/FastAPI-0.110%2B-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/SQLite-local-003B57?style=flat-square&logo=sqlite&logoColor=white" alt="SQLite">
  <img src="https://img.shields.io/badge/embeddings-on--device-6495ed?style=flat-square" alt="On-device embeddings">
  <img src="https://img.shields.io/badge/single--user-local-000000?style=flat-square" alt="Single-user local app">
</p>

---

## Why Vault.AI?

Most AI tools ask you to upload everything to someone else's server. Vault.AI takes the opposite approach:

- **Your files stay yours.** Documents, extracted text, embeddings and conversations live in a local SQLite database and data folder.
- **Answers show their receipts.** Every answer can cite the passages it used, with clickable `[1]` references.
- **You choose the model.** Use OpenAI, Anthropic, Gemini, Groq, OpenRouter, Mistral, xAI, DeepSeek, or a local Ollama model.
- **No cloud is required.** Local embeddings plus Ollama means nothing leaves your computer.
- **Keys are handled properly.** Paste a key in Settings; it is encrypted at rest and never sent back to the browser.

## What you can do

| Feature | What it gives you |
|---|---|
| **Specialists** | Separate assistants with their own instructions, provider, model and knowledge bases. |
| **Knowledge bases** | Group documents by project, course or topic. Attach one or more bases to a specialist. |
| **Grounded chat** | Answers are built from retrieved passages, not just the model's memory. |
| **Source citations** | Click a citation to see the exact passage and document it came from. |
| **Bring your own provider** | Use a cloud provider for speed or Ollama for a fully local setup. |
| **Safe key storage** | App-managed keys are encrypted with a local master key and shown only as `…1234`. |
| **Big files** | Uploads are streamed to disk and processed in the background. No size limit by default. |
| **Folders and instructions** | Drop whole folders. Files named `instructions.md` (and friends) become trusted standing instructions. |
| **Search preview** | Test retrieval in a knowledge base before asking a specialist a question. |

## Quick start

**Requirements:** Python 3.11+ (3.12 recommended), Node.js 18+ only if you want to run the UI tests. Ollama is optional.

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m app                    # opens http://127.0.0.1:8000
```

The first launch downloads the default local embedding model (about 90 MB) and tests it automatically. It is tested again every time Vault.AI opens, so uploads are ready without visiting a settings page. No `.env` file is required.

### Your first five minutes

1. Open **Settings → Cloud provider API keys** and paste a key into a provider you want to use. Press **Save key**; Vault.AI tests the connection immediately.
2. Open **Knowledge bases → Create**, then drop files or a whole folder onto the page.
3. Open **Specialists → New specialist**, choose a provider and model, attach your knowledge base, and save.
4. Open the specialist's chat and ask a question. Click a source chip to see the passage behind an answer.

If you prefer a local-only setup, skip step 1 and choose **Ollama (local)** as the provider in step 3.

## AI providers

| Provider | Runs | Key | Notes |
|---|---|---|---|
| OpenAI | Cloud | `OPENAI_API_KEY` | GPT models. |
| Anthropic | Cloud | `ANTHROPIC_API_KEY` | Claude models. |
| Google Gemini | Cloud | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | Gemini models; free tier available. |
| Groq | Cloud | `GROQ_API_KEY` | Fast hosted open models; free tier available. |
| OpenRouter | Cloud | `OPENROUTER_API_KEY` | One key for many providers and models. |
| Mistral | Cloud | `MISTRAL_API_KEY` | Mistral models. |
| xAI | Cloud | `XAI_API_KEY` | Grok models. |
| DeepSeek | Cloud | `DEEPSEEK_API_KEY` | DeepSeek models. |
| Ollama | Your computer | No key | Uses `OLLAMA_URL`, default `http://localhost:11434`. |

Only text/chat models are listed in the UI. Audio, safety, embedding and image models are filtered out. Per-provider defaults can be set with `<PROVIDER>_MODEL`, for example `OPENAI_MODEL=gpt-4o-mini`. Use `<PROVIDER>_BASE_URL` for a proxy or self-hosted gateway.

## API keys and privacy

The easiest way to add a key is **Settings → Cloud provider API keys**. App-saved keys:

- are encrypted at rest in SQLite using AES-GCM (with an HMAC-SHA256 fallback);
- are protected by a master key at `backend/data/.secret_key` with owner-only permissions;
- are never returned to the browser — Settings only receives the last four characters and the key source;
- can be removed with **Remove saved key**, which falls back to a key from `backend/.env` if one exists.

You can still use `backend/.env` instead. Copy `.env.example` to `backend/.env` and fill in only the providers you need. A key saved in Settings overrides the value in `.env`.

Vault.AI is a single-user local app and has no login. Do not expose it to the public internet as-is.

### What leaves your machine?

- **Files, extracted text, embeddings and conversation history** are stored locally in `backend/data/`.
- **With a cloud provider**, the prompt and the retrieved passages needed for that answer are sent to the provider you chose.
- **With Ollama**, the model runs locally; no document text leaves your computer.
- There is no telemetry or analytics.

## Completely local

1. Install [Ollama](https://ollama.com) and keep it running.
2. Pull a chat model:

   ```bash
   ollama pull llama3.2
   ```

3. In Vault.AI, create or edit a specialist and choose **Ollama (local)** as the provider, then pick the installed model.

Embeddings always run locally. Local models are slower than cloud models, especially on the first answer while the model loads.

## Documents

Vault.AI accepts PDF (text-based), DOCX, Markdown, TXT, CSV, JSON, HTML and common source-code files. You can drop individual files or an entire folder; subfolders and structure are kept.

- **No size limit by default.** Large files are streamed to disk and processed in parts so memory stays flat. Set `UPLOAD_LIMIT_MB` if you want a cap.
- **Duplicates are detected** by SHA-256 and reused instead of stored twice.
- **Junk is skipped** with a summary: hidden files, `node_modules`, `__pycache__`, unsupported types and empty files.
- **Progress is visible.** Documents become searchable when processing finishes; deleting one mid-way stops its work.
- **Instructions files** named `instructions.md`, `system-prompt.txt`, `persona.md`, `agents.md` or `claude.md` become trusted standing instructions. You can also switch any document to "Use as instructions". They are capped at 8,000 characters and are never searched or cited. Ordinary documents stay untrusted data and cannot instruct the AI.
- **Scanned PDFs need OCR**, which is not included yet. If a PDF is only images, extraction will not find text.

## Answers with sources

When sources are on, answers include numbered citations. Click one to reveal the passage, document and section. Passages that were retrieved but not cited are available in a collapsed list, so you can see what else was found.

You can turn sources off in **Settings → Answers → Show sources and citations**. The answer is still grounded in your documents; it just hides the citation UI.

## How it works

```text
Browser UI (vanilla JavaScript, no build step)
        │
        ▼
FastAPI backend ────────────── SQLite: documents, chunks, embeddings,
        │                              conversations, settings
        ├── ingestion: detect → parse → chunk
        ├── embeddings: local fastembed model
        ├── retrieval: cosine search over SQLite
        └── provider adapter → cloud API or local Ollama
```

Files and embeddings never leave the machine. With a cloud provider, Vault.AI makes model-list and connection-test requests to that provider; when you ask a question, it sends the prompt and the retrieved passages for that answer. With Ollama, all of that stays local.

## Configuration

Most people never need to edit configuration. Use Settings for keys and provider choices. If you do want a file, copy `.env.example` to `backend/.env`.

| Variable | Default | Purpose |
|---|---|---|
| `DATA_DIR` | `./data` | SQLite database, uploaded files and the local key file. |
| `EMBEDDER` | `fastembed` | `fastembed` (light) or `sentence-transformers` (large, needs `requirements-ml.txt`). |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model. |
| `EMBEDDING_DIM` | `384` | Embedding dimension; must match the model. |
| `UPLOAD_LIMIT_MB` | `0` | Per-file upload cap in MB. `0` means no limit. |
| `MIN_SIMILARITY` | `0.25` | Minimum retrieval similarity. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Text splitting; overlap must be smaller than size. |
| `TOP_K` | `5` | Number of passages retrieved per question. |
| `MAX_CONTEXT_TOKENS` | `6000` | Maximum retrieved context sent to the model. |
| `OLLAMA_URL` | `http://localhost:11434` | Local Ollama server. |
| `<PROVIDER>_MODEL` | provider default | Default model, e.g. `OPENAI_MODEL`. |
| `<PROVIDER>_BASE_URL` | provider default | Proxy or compatible gateway URL. |
| `ALLOWED_ORIGINS` | empty | Comma-separated CORS origins for a separate frontend. |

`MAX_UPLOAD_MB` is from an older version and is ignored; use `UPLOAD_LIMIT_MB`.

## Project layout

```text
backend/
  app/
    main.py          FastAPI routes and app setup
    config.py        environment and runtime settings
    db.py            SQLite schema and repository
    keystore.py      encrypted app-managed API keys
    ingestion/       file detection, parsing and chunking
    embeddings/      local embedding interface and factory
    providers/       cloud and Ollama adapters
    rag/             prompt construction and citations
    static/          the UI (plain HTML, CSS and JavaScript)
  tests/             backend tests and jsdom UI smoke tests
docs/
  vault-logo-light.png
```

## Development

Backend tests use a deterministic fake embedder and fake providers, so they need no API keys or quota:

```bash
cd backend
pip install -r requirements-dev.txt
pytest -q
```

UI smoke tests use jsdom against a live fake-backed server:

```bash
# terminal 1
cd backend
PYTHONPATH=. python tests/serve_fake.py 8765 /tmp/vault-flag

# terminal 2
cd backend/tests/ui_smoke
npm install
node smoke.mjs http://127.0.0.1:8765 /tmp/vault-flag
```

The flag file is used to simulate a rejected provider key during the test; the smoke test creates and removes it itself.

## Known limitations

- **Provider adapters are tested against mocked HTTP only.** Endpoints and headers follow the providers' documented formats, but live services may need small fixes. Use **Settings → Test connection** first.
- **Model type filtering is inferred from model IDs.** An unusual ID could be classified incorrectly.
- **Real-browser folder drag-and-drop is not covered by the automated UI test.** The folder-walking logic is tested with simulated entries.
- **Search is exact cosine similarity over SQLite.** This is fast for tens of thousands of passages, not millions.
- **HTML files over 50 MB are rejected.** JSON files over 50 MB are indexed as plain text.
- **No authentication.** Run it on localhost or a trusted network only.

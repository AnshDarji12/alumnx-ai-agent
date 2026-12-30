# Alumnx AI Agent

Starter monorepo for the Alumnx AI FDE Talent Hunt project.

## Project layout

- `backend/` — FastAPI API and Python tests.
- `frontend/` — Next.js chat shell.
- `docs-architecture.excalidraw` — editable system architecture.
- `docs/architecture-submission.md` — detailed architecture and email draft.

## Run the backend

From `backend/`, create and activate a virtual environment, then install the
dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item ..\.env.example ..\.env
python -m uvicorn alumnx_agent.main:app --reload --env-file ..\.env
```

The health check is at `http://localhost:8000/healthz`. The agent uses Google's
`google-genai` SDK from its backend harness, configured to call the Alumnx FDE
Gemini endpoint (not Google's public endpoint). Its default generation model is
`gemini-3.5-flash-lite`; embeddings default to `gemini-embedding-001`.

The context-engineering harness bounds history and retrieved evidence, marks
retrieved context as untrusted, requires source-grounded answers, and returns
per-query token/cost metadata. Model requests are capped at 200 KB and 4,096
output tokens. SDK retries are disabled so rate-limit errors are surfaced
without hidden repeat requests. When no evidence is retrieved, the agent does
not call the model. Conversation totals include generation calls with returned
token metadata; embedding calls are not yet included in those totals.

Generated answers must put one factual statement on each line and end each
line with citation IDs from the retrieved evidence. The output gate rejects
missing, misplaced, or unknown citations. This is a structural citation check;
it does not independently prove semantic entailment between each claim and its
source.

Copy `.env.example` to `.env` and set `GEMINI_FDE_TALENT_HUNT_KEY` locally;
never paste the key into source code, chat, logs, or Git. `.env` is ignored by
Git. Keep `GEMINI_BASE_URL` set to the provided FDE endpoint. The key guide
states that requests/replies are visible to organizers, and limits usage to
₹50/month, 30 requests/minute, and 200 KB per request. Use synthetic data only;
do not send confidential or personal resume information.

With the key available in the current PowerShell session as
`$env:GEMINI_FDE_TALENT_HUNT_KEY`, check its remaining spend without putting
the key itself in command history:

```powershell
curl.exe https://fde-talent-hunt-geminikeys.onrender.com/v1/usage `
  -H "Authorization: Bearer $env:GEMINI_FDE_TALENT_HUNT_KEY"
```

When `DATABASE_URL`, `GEMINI_FDE_TALENT_HUNT_KEY`, and
`ALUMNX_KB_DOCUMENT_VERSION` are configured, `main.py` composes the hosted
PostgreSQL retriever and the context-engineering agent. With none of those
settings present, `/api/v1/chat` stays explicitly unconfigured (`503`); partial
configuration fails at startup instead of silently falling back. Real KB
document import and a live database migration are still pending. Conversation
messages, sources, per-query usage events, and conversation totals are now
implemented against the hosted PostgreSQL schema.

Persistent application data is designed for Railway-hosted PostgreSQL with
`pgvector`; SQLite and localhost database URLs are intentionally rejected.
For local app development, set `DATABASE_URL` to a separate hosted development
database in `.env` (never use the production URL). Automated tests use isolated
in-memory/fake dependencies and do not require or write to a database. The
database migration command, run from `backend/` after a hosted development URL
has been configured, is:

```powershell
python -m alembic -c alembic.ini upgrade head
```

The migrations create versioned Knowledge Base chunks, conversation/message
history, and per-stage usage events, plus a cosine-vector index and an English
full-text index. Chunking preserves document sections and uses a starting
budget of 2,400 characters with 240 characters of overlap; these are initial
evaluation settings, not assumed optimal token counts. The retriever combines
vector and keyword rankings. Do not run the migrations until Railway
PostgreSQL is provisioned and the development connection string is configured;
no database has been provisioned by this project yet.

After the hosted development database is configured and migrated, start the
database-backed local API with the regular command above. `ALUMNX_KB_DOCUMENT_VERSION`
must identify the KB revision that has been indexed. The API can restore saved
history through `GET /api/v1/conversations/{conversation_id}`. The browser
persists only that conversation ID; message contents and usage remain in the
hosted database. Authentication and conversation ownership checks are not
implemented yet, so this API must not be exposed publicly or deployed.

Run backend tests from `backend/`:

```powershell
python -m pytest
```

## Run the frontend

From `frontend/`:

```powershell
npm install
npm run dev
```

Set `NEXT_PUBLIC_API_BASE_URL` to the backend URL when it differs from
`http://localhost:8000`.

## Local-first workflow

Run the backend and frontend locally and finish the Knowledge Base integration
before choosing deployment settings. The API remains intentionally unconfigured
until the hosted development database is migrated, the source document is
indexed, and runtime settings are present: `/healthz` should report healthy,
while `/api/v1/chat` returns `503` without the configured agent.

The existing GitHub Actions CI workflow runs backend tests and frontend
lint/build on pushes and pull requests. No deployment workflow is configured.
After local retrieval, chat, privacy, and regression tests pass, Railway can be
configured as a separate deployment step; nothing deploys automatically today.

## Configuration and safety

Copy the root `.env.example` to `.env` for local configuration. Keep API keys
and your personal Alumnx MCP URL out of source control and browser code. Use
only the MCP job-search tools; do not call `post_job`. Test resume upload with
synthetic resumes only when using the FDE key, because its prompts and replies
are visible to organizers.
If an API key has been shared in a chat, public issue, or repository, revoke it
and create a replacement before use.

The GitHub Actions CI workflow runs backend tests and frontend lint/build on
pushes and pull requests. SDK integration tests use a fake transport; they do
not call the paid FDE endpoint. The KB indexing/retrieval and durable memory
code require validation against a provisioned hosted development database and
the real source document. Resume parsing, MCP search, feedback persistence,
and dashboard analytics remain to be implemented.

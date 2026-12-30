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
not call the model.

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

The chat endpoint remains `503` until a Knowledge Base retriever is configured
with `create_configured_app(retriever=..., memory=...)`. Real KB ingestion and
persistent conversation storage are still planned integrations.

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
before choosing deployment settings. The current API is intentionally an
unconfigured scaffold until a real Knowledge Base retriever is wired: `/healthz`
should report healthy, while `/api/v1/chat` returns `503` until that happens.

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
not call the paid FDE endpoint. KB ingestion/retrieval, resume parsing, MCP
search, feedback persistence, durable memory, and dashboard analytics remain
to be implemented.

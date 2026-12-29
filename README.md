# Alumnx AI Agent

Starter monorepo for the Alumnx AI FDE Talent Hunt project.

## Project layout

- `backend/` — FastAPI API and Python tests.
- `frontend/` — Next.js chat shell.
- `docs-architecture.excalidraw` — editable system architecture.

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

The health check is at `http://localhost:8000/healthz`. The backend now has an
explicit Gemini LLM gateway (`backend/src/alumnx_agent/gateway.py`) and a
context-engineering harness (`backend/src/alumnx_agent/context_engineering.py`).
The harness bounds history and retrieved evidence, marks retrieved context as
untrusted, requires source-grounded answers, and returns per-query token/cost
metadata. When no evidence is retrieved, it does not call the model.

Configure `GEMINI_API_KEY` and the optional model pricing values from
`.env.example`. Wire a Knowledge Base adapter and optional memory store through
`create_configured_app(retriever=..., memory=...)`. The chat endpoint remains
`503` until an agent is configured; retrieval and persistent conversation
storage are the next integrations. The API does not invent a default answer.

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

## Configuration and safety

Copy the root `.env.example` to `.env` for local configuration. Keep API keys
and your personal Alumnx MCP URL out of source control and browser code. Use
only the MCP job-search tools; do not call `post_job`. Test resume upload with
your own or synthetic resume only.

The API, gateway, and context assembly are covered by tests. KB ingestion and
retrieval, resume parsing, MCP search, feedback persistence, durable memory,
and dashboard analytics remain to be implemented.

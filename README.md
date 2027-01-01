# Alumnx AI Agent

A full-stack, WhatsApp-style Alumnx assistant. The app combines a Next.js
client, a FastAPI backend, PostgreSQL/pgvector knowledge retrieval, Google
sign-in, Gemini through the assigned FDE endpoint, and optional read-only
Alumnx Jobs MCP search.

## Repository map

```text
backend/
  src/alumnx_agent/
    agents/         Chat orchestration, routing, sentiment, resume workflow
    integrations/   Gemini, Google OAuth, Alumnx Jobs
    knowledge/      KB ingestion, indexing, retrieval
    observability/  Safe telemetry and opt-in tracing
    persistence/    PostgreSQL models and stores
    rate_limiting/  Shared API and model request limits
    security/       Authentication and output redaction
    api.py          HTTP routes and API contracts
    main.py         ASGI application entry point
    runtime.py      Application composition
frontend/           Next.js user interface and same-origin API proxy
backend/migrations/ Alembic database migrations
docs/               Developer and architecture documentation
```

## Start here

- [Developer guide](docs/development.md) — local setup, configuration, tests,
  migrations, KB indexing, analytics, and deployment checks.
- [Architecture submission](docs/architecture-submission.md) — request flows,
  model/tool boundaries, data design, and implementation status.
- [Editable architecture diagram](docs-architecture.excalidraw)

## Quick start

Use Python 3.11+ and Node.js 22. Copy `.env.example` to `.env`, configure the
required backend values, then run the API from `backend/`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn alumnx_agent.main:app --reload --env-file ..\.env
```

Run the frontend from `frontend/`:

```powershell
npm ci
npm run dev
```

The backend health check is `http://localhost:8000/healthz`. See the
[developer guide](docs/development.md) before connecting a database or
configuring Google sign-in.

## Quality checks

From `backend/`:

```powershell
python -m pytest
```

From `frontend/`:

```powershell
npm run lint
npm run build
```

Backend tests use fake or isolated dependencies; they do not call the paid FDE
endpoint or require a database. The offline golden tests validate application
behavior and citation structure, not semantic correctness of live model output.

## Important operating limits

- Never commit API keys, OAuth secrets, database credentials, or personal
  resume data. Use synthetic resumes with the FDE key.
- Citation validation is structural; the email/phone/US-SSN redactor is narrow
  and is not a general PII detector.
- The optional `$0.55` monthly model budget is an application estimate using
  reference prices. It does not limit or guarantee FDE provider billing.
- Review the target database and current Alembic revision before migrating.
  Production deployments and migrations are manual; do not assume a push
  deploys or migrates the app.

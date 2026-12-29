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
python -m uvicorn alumnx_agent.main:app --reload
```

The health check is at `http://localhost:8000/healthz`. The chat endpoint
returns an explicit `503` until an agent implementation is configured; it
never returns a made-up answer.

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

The initial backend contract is test-driven. KB grounding, resume parsing,
MCP search, feedback persistence, token accounting, and dashboard analytics
are planned next; they are not represented as implemented in this starter.

# Developer and operations guide

This guide covers local setup, testing, database changes, Knowledge Base
indexing, and the manual Railway release path. Use a separate development
database for local work. Never point local commands at production.

## Prerequisites

- Python 3.11 or newer
- Node.js 22 and npm
- A PostgreSQL database with `pgvector` enabled
- Google Web OAuth client credentials
- The assigned Alumnx FDE Gemini key for model-backed features

The backend intentionally rejects SQLite and local PostgreSQL URLs. Automated
tests use fakes and do not need a database or live provider credentials.

## Configure the environments

From the repository root, copy the example files:

```powershell
Copy-Item .env.example .env
Copy-Item frontend\.env.example frontend\.env.local
```

Edit `.env` locally. Do not commit it, paste it into chat, or expose secrets
through a `NEXT_PUBLIC_` variable.

| Variable | Required for | Notes |
|---|---|---|
| `DATABASE_URL` | Database-backed API and indexing | Use the hosted development database's TCP URL, not a local or production database. |
| `GEMINI_FDE_TALENT_HUNT_KEY` | Model and embedding calls | Server-side only; requests and responses may be visible to organizers. |
| `ALUMNX_KB_DOCUMENT_VERSION` | KB retrieval | Set to the version printed by the indexing command. |
| `OIDC_ISSUER`, `OIDC_AUDIENCE`, `OIDC_JWKS_URL` | Authenticated API | For Google, use the values in `.env.example`; the audience is the OAuth client ID. |
| `GOOGLE_OIDC_CLIENT_SECRET` | Google sign-in code exchange | Backend only. |
| `RATE_LIMIT_HMAC_KEY` | Shared rate limits | Generate a random private value locally. |
| `ALLOWED_ORIGINS` | Browser-to-API requests | Exact frontend origins, comma-separated, without paths or trailing slashes. |
| `NEXT_PUBLIC_OIDC_CLIENT_ID` | Frontend sign-in | Same OAuth client ID as backend `OIDC_AUDIENCE`. |
| `NEXT_PUBLIC_API_BASE_URL` | Local frontend API calls | Use `http://localhost:8000` locally. Leave unset on Railway to use the same-origin proxy. |
| `ALUMNX_MCP_URL` | Alumnx Jobs search | Optional; server-side endpoint for approved read-only search tools. |
| `ANALYTICS_ADMIN_SUBJECTS` / `ANALYTICS_ADMIN_EMAILS` | Analytics dashboard | Comma-separated allowlist; email addresses must be verified by the identity provider. |
| `REDIS_URL` | Retrieval cache | Optional. Cache failures fall back to PostgreSQL retrieval. |
| `ALUMNX_LANGSMITH_ENABLED`, `LANGSMITH_API_KEY` | LangSmith metadata traces | Optional and disabled by default; never enable automatic prompt/response tracing. |
| `GEMINI_MONTHLY_ESTIMATED_BUDGET_USD` | Application model-cost guard | Optional; example is `$0.55`. Requires migration `0008`. |

The example Gemini prices are public reference rates, not a verified FDE price
schedule. The application cap limits its own estimate; the FDE `/v1/usage`
endpoint remains authoritative for provider usage and billing.

Google Identity Services uses a popup authorization-code flow. Add each
frontend origin (for example `http://localhost:3000`) to the Google OAuth
client's authorized JavaScript origins. The backend exchanges the one-time
code using its server-only OAuth secret. The frontend never receives that
secret, the Gemini key, or MCP credentials.

## Run locally

### Backend

From `backend/`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn alumnx_agent.main:app --reload --env-file ..\.env
```

The health check is `http://localhost:8000/healthz`. Without full backend
configuration, the health check can still work while agent routes return
`503`; this is intentional rather than a silent fallback.

### Frontend

From `frontend/`:

```powershell
npm ci
npm run dev
```

The local frontend runs at `http://localhost:3000`. Configure its public OAuth
client ID and API URL in `frontend/.env.local`; keep secrets in the root
backend `.env` only.

## Test and lint

Run the backend suite from `backend/`:

```powershell
python -m pytest
```

Run frontend checks from `frontend/`:

```powershell
npm run lint
npm run build
```

GitHub Actions runs these checks on pushes and pull requests. Backend tests
use fake SDK transports and synthetic fixtures. The offline golden tests cover
supported answers, abstention, unknown citations, follow-up context, and
identifier redaction. They do not call a live model or score semantic
entailment, and normal chat does not call a second judge model.

## Database migrations

Migration files are in `backend/migrations/versions/`; the current source
chain ends at `0008_estimated_model_budget`. Before applying a migration:

1. Confirm that `DATABASE_URL` identifies the intended **non-production**
   database. Do not print or share its credentials.
2. From `backend/`, inspect the current revision:

   ```powershell
   python -m alembic -c alembic.ini current
   ```

3. Review the pending migration(s), then apply them:

   ```powershell
   python -m alembic -c alembic.ini upgrade head
   ```

Migration `0007_retrieval_feedback_sources` stores cited-source attribution
for feedback analytics. Migration `0008_estimated_model_budget` creates the
shared monthly reservation tables; apply it before configuring the budget
guard. Source files being present does not mean a remote database was
migrated. Migrations are manual and must not be run against production without
an explicit reviewed release plan and backup.

## Index the Knowledge Base

After migrations, run from `backend/` with the development database and Gemini
key configured:

```powershell
python -m alumnx_agent.knowledge.index_knowledge_base
```

The command fetches the configured public Alumnx Overview document, parses
sections, chunks and embeds the content, then upserts it into PostgreSQL. It
prints a stable document version; set that exact value as
`ALUMNX_KB_DOCUMENT_VERSION` for the API and restart the backend. Re-index and
update the version when the source document changes. Indexing makes provider
requests, so monitor the FDE usage endpoint and do not use private source
content.

## Analytics, tracing, and cost

- The dashboard is served at `/analytics`. Configure
  `ANALYTICS_ADMIN_SUBJECTS` or verified `ANALYTICS_ADMIN_EMAILS`; browser
  roles are not used for authorization.
- `ALUMNX_LANGSMITH_ENABLED=true` opts into allowlisted metadata traces.
  Prompts, answers, resume data, user identifiers, and conversation IDs are
  excluded from trace metadata.
- `GEMINI_MONTHLY_ESTIMATED_BUDGET_USD` enables a shared PostgreSQL-backed
  application estimate. Requests reserve UTF-8 input-byte and maximum-output
  estimates before calling the provider. Generation reservations settle using
  returned usage; embeddings settle at the reserved estimate because embedding
  usage metadata is unavailable. Ambiguous provider failures keep the
  reservation until month rollover.
- The estimate is not an invoice or a guarantee against FDE-side charges.
  Check usage with:

  ```powershell
  curl.exe https://fde-talent-hunt-geminikeys.onrender.com/v1/usage `
    -H "Authorization: Bearer $env:GEMINI_FDE_TALENT_HUNT_KEY"
  ```

- Generated KB answers and resume recommendations redact high-confidence
  email, phone-like, and US SSN patterns. This is not a complete PII detector.
  Citation checks verify source IDs and placement, not claim entailment.

Use synthetic resume data with the assigned FDE key. Raw uploads and extracted
resume text are processed in memory and are not persisted; only a minimized
profile is sent to the approved read-only job-search tools.

## Railway release checklist

There is no automatic deployment or migration workflow. A release operator
must coordinate frontend, backend, and database changes:

1. Run backend tests and frontend lint/build.
2. Review and apply required migrations to the intended environment before
   enabling code that depends on them.
3. Configure backend secrets and database settings privately. Keep the API
   service private.
4. Set the frontend's `ALUMNX_API_INTERNAL_URL` to the private API service
   address. Leave `NEXT_PUBLIC_API_BASE_URL` unset so the browser uses the
   same-origin proxy.
5. Set backend `ALLOWED_ORIGINS` to the exact deployed frontend origin, and
   add that origin to the Google OAuth client's authorized JavaScript origins.
6. Match `NEXT_PUBLIC_OIDC_CLIENT_ID` with backend `OIDC_AUDIENCE`.
7. Set `ALUMNX_KB_DOCUMENT_VERSION` to an indexed version; configure analytics
   admins and optional Redis only when needed.
8. Smoke-test health, Google sign-in, a grounded KB question, conversation
   restore, dashboard authorization, and a synthetic resume upload. Check
   logs and the FDE usage endpoint without exposing credentials.

Do not treat a successful source build or GitHub push as proof that Railway
services, environment variables, database migrations, or KB indexing are
ready.

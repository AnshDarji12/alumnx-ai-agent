# Backend API

The backend is a FastAPI application with Pydantic request and response
contracts. On Railway, the browser normally calls the Next.js same-origin
proxy, which forwards requests to the private API service.

## API surface

| Method | Path | Purpose | Access |
|---|---|---|---|
| `GET` | `/healthz` | Service health response | Public |
| `POST` | `/api/v1/auth/google/exchange` | Exchange one-time Google authorization code for a verified ID token | Google origin and request-header checks |
| `POST` | `/api/v1/chat` | Chat reply, sources, and usage | Bearer identity |
| `POST` | `/api/v1/resume/recommendations` | Upload resume bytes for job recommendations | Bearer identity |
| `GET` | `/api/v1/conversations/{conversation_id}` | Load owner-scoped history, usage, and feedback | Bearer identity |
| `POST` | `/api/v1/conversations/{conversation_id}/feedback` | Append a `Happy`, `Neutral`, or `Not happy` rating | Bearer identity |
| `GET` | `/api/v1/admin/analytics?days=30` | Read analytics for 1–90 days | Analytics-admin identity |

The chat body contains a non-empty `message` (up to 8,000 characters) and an
optional conversation UUID. Resume recommendations send the file as the
request body with `x-resume-filename`; uploads are limited to 5 MB. Feedback
ratings are append-only signals, separate from optional AI sentiment.

## Authentication and request flow

1. The browser requests a Google Identity Services authorization-code popup.
2. It sends the one-time code to `/api/v1/auth/google/exchange`, with the
   expected `X-Requested-With` header.
3. The backend checks the exact request origin against `ALLOWED_ORIGINS` and
   exchanges the code using server-only OAuth credentials.
4. The browser keeps the returned short-lived ID token in session storage and
   sends it as a bearer token for protected API calls.
5. The backend verifies signature, issuer, and audience, and scopes
   conversation reads/writes to the verified subject.

Analytics authorization is enforced by the backend allowlist
(`ANALYTICS_ADMIN_SUBJECTS` and/or verified `ANALYTICS_ADMIN_EMAILS`), not by
the browser UI.

## Same-origin proxy

The Next.js route `frontend/app/api/[...path]/route.ts` forwards the method,
path, query string, selected request headers, and body to
`ALUMNX_API_INTERNAL_URL`. It preserves selected response headers, including
request ID and retry information. If the backend cannot be reached, the proxy
returns an explicit service error. This keeps the private backend URL out of
browser configuration in the Railway setup.

## Errors and limits

Validation/authentication failures return explicit 4xx responses. Rate limits
and the optional estimated-budget cap return `429`; unavailable model or job
services return gateway errors; unhandled server errors return a generic
message with a request ID. Do not log bearer tokens, OAuth codes, resumes, or
provider credentials.

`/healthz` confirms the process is responding; it does not prove that Google
sign-in, the database, model credentials, Knowledge Base indexing, or the
optional job search is configured. See the
[development guide](../development.md) for setup and release checks.

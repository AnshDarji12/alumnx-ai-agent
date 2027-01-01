# Frontend

The client is a Next.js App Router application. It provides the chat
experience, Google sign-in, conversation restore, resume upload, feedback,
and the restricted analytics page.

## UI-to-service flow

```text
Browser
  -> Next.js app routes and client components
  -> /api/* same-origin proxy (Railway)
  -> private FastAPI service
```

For local development, `NEXT_PUBLIC_API_BASE_URL` can point the browser
directly at the local API. In the Railway setup, leave it unset and configure
`ALUMNX_API_INTERNAL_URL` on the frontend service to use the same-origin
proxy.

## Main routes and modules

| Path / module | Responsibility |
|---|---|
| `frontend/app/page.tsx` | Chat interface, conversation lifecycle, feedback, and resume recommendations |
| `frontend/app/auth/callback/page.tsx` | Authentication callback screen |
| `frontend/app/analytics/page.tsx` | Analytics dashboard UI |
| `frontend/app/api/[...path]/route.ts` | Server-side proxy to the private backend |
| `frontend/lib/oidc.ts` | Google popup code flow and short-lived session helpers |
| `frontend/app/layout.tsx` | Shared page shell and metadata |
| `frontend/app/globals.css` | Global styles |

## Session and security boundaries

Google sign-in uses a popup authorization-code flow. The frontend sends the
code to the backend and stores the returned short-lived identity token in
`sessionStorage`; it does not receive the Google client secret, model key, MCP
credentials, or database URL. The UI's analytics route is not an authorization
boundary: the backend checks the configured administrator allowlist.

Never put private credentials into `NEXT_PUBLIC_*` settings. Those values are
exposed to the browser. For local setup and required environment variables,
see the [development guide](../development.md).

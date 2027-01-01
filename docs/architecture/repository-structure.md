# Repository structure

The repository separates the Next.js client, Python API, database migrations,
tests, and architecture/operations documentation.

```text
.
├── README.md                         # Visual architecture overview and guide index
├── docs/
│   ├── architecture-submission.md    # Architecture documentation index
│   ├── architecture-submission.pdf   # Older exported snapshot
│   ├── development.md                # Setup, tests, indexing, operations
│   └── architecture/
│       ├── api.md                    # HTTP/API boundary
│       ├── frontend.md               # Next.js app
│       ├── harness.md                # Agent orchestration
│       ├── llmops.md                 # Models, RAG, evaluation, observability
│       └── repository-structure.md   # This page
├── backend/
│   ├── src/alumnx_agent/
│   │   ├── agents/                   # Context orchestration, routing, resume, sentiment
│   │   ├── integrations/             # Gemini, Google OAuth, Jobs MCP
│   │   ├── knowledge/                # Source parsing, chunking, indexing, retrieval
│   │   ├── observability/            # Safe telemetry and optional tracing
│   │   ├── persistence/              # PostgreSQL models and repositories
│   │   ├── rate_limiting/            # Shared request limits
│   │   ├── security/                 # OIDC authentication and output safety
│   │   ├── agent_factory.py          # Agent composition
│   │   ├── api.py                    # Routes and Pydantic contracts
│   │   ├── main.py                   # ASGI entry point
│   │   └── runtime.py                # Production dependency composition
│   ├── migrations/                   # Alembic migration history
│   ├── tests/                        # Backend unit and offline golden tests
│   ├── pyproject.toml                # Package and test configuration
│   └── requirements.txt
├── frontend/
│   ├── app/                          # App Router pages, proxy, styles
│   ├── lib/                          # Browser identity/session helpers
│   ├── package.json
│   └── next.config.ts
├── .github/workflows/                # CI checks
└── docs-architecture.excalidraw      # Editable full-stack diagram
```

## Ownership by layer

- `agents/` coordinates user-facing workflows; it does not own provider SDK
  details or database schema.
- `integrations/` adapts external services and provider SDKs.
- `knowledge/` owns ingestion and retrieval of versioned Alumnx material.
- `persistence/` owns database access and durable state.
- `api.py` defines the HTTP boundary; `runtime.py` wires production
  implementations into it.
- `frontend/app/api/` is the Next.js server-side forwarding boundary; browser
  UI code lives in App Router pages.
- Tests are colocated at the backend project level in `backend/tests/`;
  migrations are in `backend/migrations/`.

For flow and behavior by component, see the [harness](harness.md),
[API](api.md), and [frontend](frontend.md) guides.

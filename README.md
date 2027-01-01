# Alumnx AI Agent

A full-stack, WhatsApp-style assistant for Alumnx. This README is the visual
architecture overview; the focused guides below explain each system boundary.

## System architecture

```mermaid
flowchart LR
    user["User"]

    subgraph web["Web app · Next.js"]
        ui["Chat, resume upload,<br/>conversation history, analytics"]
        proxy["Same-origin API proxy"]
    end

    subgraph api["Backend · FastAPI"]
        boundary["API contracts<br/>Auth · validation · limits"]
        harness["Python agent harness<br/>Deterministic route selection"]
        gate["Output gate<br/>Citation IDs · limited redaction"]
    end

    subgraph capabilities["Bounded capabilities"]
        retrieval["Hybrid KB retrieval"]
        resume["Local resume parsing<br/>Profile minimization"]
        jobs["Read-only Alumnx Jobs MCP"]
        model["Gemini client<br/>Assigned FDE endpoint"]
    end

    subgraph data["Application data · PostgreSQL"]
        vectors["KB chunks<br/>pgvector + full-text search"]
        history["Conversations · usage"]
        feedback["Feedback events"]
        limits["Shared rate limits<br/>Optional budget reservations"]
    end

    kb["Curated Alumnx KB"] --> ingest["Offline indexer<br/>Chunk · embed · version"]
    ingest --> vectors
    user --> ui --> proxy --> boundary --> harness
    harness --> retrieval --> vectors
    retrieval --> model --> gate
    boundary --> resume --> jobs
    jobs --> gate
    gate --> history
    harness --> history
    boundary --> limits
    boundary --> feedback
    boundary --> ui
    history --> ui
    feedback --> ui

    ci["GitHub Actions<br/>Tests · lint · build"] -. quality gate .-> api
    telemetry["Sanitized telemetry<br/>Optional LangSmith metadata"] -. observe .-> harness
```

The harness uses fixed application routes; the model does not get arbitrary
tool access. Knowledge answers use retrieved evidence, while resume processing
parses files locally and sends a minimized profile only to the approved,
read-only job search integration.

## Architecture guides

| Area | Guide |
|---|---|
| Harness | [Request lifecycle, routing, context assembly, tool boundaries](docs/architecture/harness.md) |
| LLMOps | [Models, RAG/indexing, evaluation, traces, and cost controls](docs/architecture/llmops.md) |
| API | [Endpoints, authentication, validation, and proxy behavior](docs/architecture/api.md) |
| Frontend | [Next.js routes, session handling, and UI-to-API flow](docs/architecture/frontend.md) |
| Repository structure | [Backend, frontend, tests, and migrations map](docs/architecture/repository-structure.md) |
| Editable diagram | [Excalidraw source](docs-architecture.excalidraw) |

## Run and operate

- [Development guide](docs/development.md) — setup, environment, tests,
  database migrations, KB indexing, and Railway release checklist.
- [Architecture guide index](docs/architecture-submission.md) — map of the
  separated architecture documents.

Quick start prerequisites: Python 3.11+, Node.js 22, and a configured `.env`.
Follow the [development guide](docs/development.md) before connecting a
database or setting up Google sign-in.

## Important limits

- Never commit credentials or personal resume data. Use synthetic resumes
  with the assigned FDE key.
- Citation checks validate source IDs and formatting; they do not prove
  semantic entailment. Output redaction is limited, not a general PII detector.
- The optional monthly model budget is an application estimate, not a guarantee
  or limit on provider billing.
- Database migrations and service deployment are environment-specific and
  manual; a GitHub push alone does not deploy or migrate the application.

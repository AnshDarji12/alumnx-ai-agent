# Architecture documentation

The architecture overview and system design diagram live in the repository
[README](../README.md). Implementation details are split into focused guides:

- [Agent harness](architecture/harness.md) — request lifecycle, routing,
  context assembly, and tool boundaries.
- [LLMOps](architecture/llmops.md) — model/provider setup, RAG, evaluation,
  traces, and cost controls.
- [Backend API](architecture/api.md) — endpoints, identity, validation, and
  frontend proxy.
- [Frontend](architecture/frontend.md) — Next.js routes, session handling,
  and client/server boundaries.
- [Repository structure](architecture/repository-structure.md) — code and
  project layout.
- [Development and operations](development.md) — local setup, testing,
  indexing, migrations, and release checklist.

The editable full-stack diagram is
[docs-architecture.excalidraw](../docs-architecture.excalidraw). The PDF in
this folder is an older exported snapshot; use the Markdown guides as the
current source of truth.

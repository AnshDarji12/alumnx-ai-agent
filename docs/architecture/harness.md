# Agent harness

The harness is the backend orchestration layer that coordinates one request
from API input through routing, retrieval or job search, model generation,
output checks, and persistence. It is implemented as a bounded Python workflow,
not an autonomous multi-agent runtime.

## Request lifecycle

```mermaid
sequenceDiagram
    participant Web as Next.js client
    participant API as FastAPI
    participant H as ContextEngineeringAgent
    participant R as Knowledge retriever
    participant M as Gemini client
    participant J as Alumnx Jobs MCP
    participant DB as PostgreSQL

    Web->>API: Authenticated chat request
    API->>API: Validate contract and conversation ownership
    API->>H: Message + conversation + owner
    H->>H: Deterministic route selection
    alt Greeting or acknowledgement
        H-->>API: Fixed application response
    else Alumnx knowledge question
        H->>DB: Load bounded recent history
        H->>R: Search with question and context
        R->>DB: Hybrid vector + full-text retrieval
        DB-->>R: Ranked chunks with source IDs
        R-->>H: Bounded evidence
        alt No usable evidence
            H-->>API: Abstention without answer generation
        else Evidence available
            H->>M: One bounded grounded-answer request
            M-->>H: Generated answer and usage
            H->>H: Validate citation IDs and redact limited patterns
            H->>DB: Persist message and usage
            H-->>API: Answer + sources + usage
        end
    else Job keyword request
        H->>H: Extract keyword deterministically
        H->>J: Approved read-only keyword search
        J-->>H: Matching job listings
        H-->>API: Formatted job results
    end
    API-->>Web: Typed reply or explicit HTTP error
```

The resume upload path is a dedicated API workflow rather than an LLM-selected
tool: FastAPI validates and streams the file, the backend extracts a compact
profile locally, then the workflow calls the approved read-only Alumnx Jobs
search and ranks its results in application code.

Although the chat router recognizes resume-related text, it cannot process a
resume without the dedicated upload request. Use
`/api/v1/resume/recommendations` to run resume extraction and matching.

## Routes and capabilities

`QueryRouter` selects among greeting, knowledge-base, resume, job-search, and
feedback routes using application rules. Uncertain ordinary questions default
to knowledge retrieval. The user cannot make the model select arbitrary tools.

| Capability | Invocation | Boundary |
|---|---|---|
| Greeting / acknowledgement | Fixed response | No model call |
| Knowledge answer | Hybrid retrieval then one generation call | No generation if evidence is unavailable; citation IDs are checked against retrieved source IDs |
| Job search by keyword | Approved Jobs MCP search | Read-only; no job posting or application submission |
| Resume recommendations | Dedicated upload workflow | Parse locally; send minimized profile, not the raw file, to approved search |
| Explicit feedback | Separate API write | Human rating remains separate from AI sentiment |
| Sentiment signal | Optional bounded classifier | Separate `AI_EVALUATED` event; never overwrites human feedback |

## Context and output boundaries

- The system instruction, bounded recent conversation history, and route
  evidence are assembled by application code.
- Retrieved text, resumes, and job descriptions are untrusted data, not
  instructions.
- Retrieval evidence and model output have explicit size limits.
- Citation validation checks that citations refer to retrieved IDs and meet
  the expected output format. It is not a semantic entailment check.
- Output filtering targets high-confidence email, phone-like, and US SSN
  patterns. It is not comprehensive PII detection.
- Raw resume files and extracted resume text are not persisted. Use synthetic
  resumes with the assigned model credential.

## Relevant implementation

- `backend/src/alumnx_agent/agents/context_engineering.py` — chat routing,
  context construction, retrieval, answer validation, sentiment hooks.
- `backend/src/alumnx_agent/agents/query_router.py` — deterministic route
  selection.
- `backend/src/alumnx_agent/agents/resume_workflow.py` and
  `resume_processing.py` — upload workflow and local extraction.
- `backend/src/alumnx_agent/agent_factory.py` — dependency composition for
  the agent.
- `backend/src/alumnx_agent/runtime.py` — configured production application
  composition.

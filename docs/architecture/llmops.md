# LLMOps, retrieval, and evaluation

This page describes how model calls, Knowledge Base indexing, observability,
and offline quality checks are controlled. Normal chat does not call a second
judge model and does not change prompts or the Knowledge Base automatically.

## Model and provider boundary

| Task | Implementation |
|---|---|
| Grounded answer generation | `gemini-3.5-flash-lite` through the assigned Alumnx FDE endpoint |
| Text embeddings | `gemini-embedding-001` using the same model and dimensions for indexing and query embeddings |
| Resume extraction | Local PDF/DOCX parsing; no model call |
| Resume job ranking | Application-side skill/experience matching |
| Sentiment | Optional bounded classification call, stored separately from human feedback |
| Routing | Deterministic Python rules; no routing model |

The model credential and endpoint are server-side only. Provider requests have
bounded input/output, timeouts, and disabled automatic SDK retries. Model and
embedding rate limits are shared through PostgreSQL when configured. Refer to
the [development guide](../development.md) for environment variables and
assigned-provider usage instructions.

## Knowledge ingestion and retrieval

```text
Curated Alumnx source
  -> parse headings, paragraphs, lists, and table rows
  -> section-aware chunks with source/version metadata
  -> gemini-embedding-001 embeddings
  -> PostgreSQL pgvector + full-text index
  -> query: vector matches + text matches
  -> reciprocal-rank fusion and bounded evidence
  -> grounded answer generation and source-ID validation
```

The indexer uses an initial 2,400-character chunk budget with 240-character
overlap. Retrieval fuses up to six vector and six full-text candidates and
packs up to six evidence chunks within a 12,000-character evidence budget.
These are current implementation settings, not validated universal
thresholds. The retrieval path does not currently apply a semantic relevance
threshold.

Re-indexing a changed source is versioned. An operator should inspect the new
version and run the evaluation suite before activating it; feedback never
edits the live Knowledge Base automatically.

## Observability and traces

Structured agent events capture stages and outcomes for application
observability. Optional LangSmith integration is disabled unless explicitly
enabled. It emits allowlisted metadata and avoids automatic prompt/response
tracing; do not put prompts, answers, resume content, user identifiers, or
conversation IDs into trace metadata.

Application logs and Railway service logs are the primary operational record.
Use request IDs to correlate API errors. Provider usage reporting is
authoritative for the assigned key; application token-cost values are
estimates.

## Evaluation and release loop

```text
Observe traces and metrics
  -> identify retrieval / prompt / model / tool / data issue
  -> reproduce with a synthetic offline test
  -> run backend regression suite and frontend checks
  -> human review of quality and configuration
  -> version and release; monitor or roll back
```

The offline golden tests exercise grounded answer behavior, abstention,
unknown citations, follow-up context, and output identifier redaction with
fake model/retrieval dependencies. They do not call a live model, judge
semantic entailment, or certify live retrieval quality. Production-quality
claims require a separately labeled evaluation set and human review.

Useful measures to track as the labeled set matures include retrieval
Recall@5, source coverage, answer correctness, citation validity, abstention
correctness, resume-match relevance, p50/p95 latency, and provider usage.

## Cost and data safety

An optional PostgreSQL-backed monthly application budget reserves a
reference-price estimate before provider requests and settles generation
reservations using returned token usage. Embedding reservations use the
reserved estimate because usage metadata is not available through the current
client interface. Ambiguous provider failures keep their reservation until
month rollover.

This estimate is not a bill, a provider-side quota, or a guarantee against
charges. Check the assigned endpoint's usage meter as described in the
[development guide](../development.md). Do not use confidential information
with the assigned FDE credential; use synthetic resume data.

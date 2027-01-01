import argparse
import asyncio
import sys

from alumnx_agent.persistence.database import (
    DatabaseConfig,
    create_database_engine,
    create_session_factory,
)
from alumnx_agent.integrations.gemini_client import GeminiClient, GeminiClientConfig
from alumnx_agent.knowledge.indexer import KnowledgeBaseIndexer
from alumnx_agent.knowledge.ingestion import chunk_sections
from alumnx_agent.knowledge.knowledge_source import (
    ALUMNX_OVERVIEW_URL,
    document_version,
    fetch_google_document_text,
    google_document_id,
    parse_overview_sections,
)
from alumnx_agent.rate_limiting.rate_limits import PostgresRateLimiter, RateLimitConfig
from alumnx_agent.persistence.model_budget import PostgresMonthlyModelBudget


async def _index(document_url: str) -> None:
    document_text = await fetch_google_document_text(document_url)
    version = document_version(document_text)
    sections = parse_overview_sections(document_text)
    chunks = chunk_sections(
        sections,
        document_title="Alumnx AI Labs Company and Program Overview",
        document_id="alumnx-overview",
        document_version=version,
    )
    if not chunks:
        raise ValueError("The exported Knowledge Base produced no indexable chunks.")

    model_config = GeminiClientConfig.from_environment()
    if model_config is None:
        raise RuntimeError("GEMINI_FDE_TALENT_HUNT_KEY is required for indexing.")
    database_config = DatabaseConfig.from_environment()
    rate_limit_config = RateLimitConfig.from_environment()
    engine = create_database_engine(database_config)
    try:
        session_factory = create_session_factory(engine)
        rate_limiter = PostgresRateLimiter(
            session_factory=session_factory,
            config=rate_limit_config,
        )
        monthly_budget = (
            PostgresMonthlyModelBudget(
                session_factory=session_factory,
                pricing_model=model_config.model,
                input_usd_per_million_tokens=(
                    model_config.input_usd_per_million_tokens
                ),
                output_usd_per_million_tokens=(
                    model_config.output_usd_per_million_tokens
                ),
                monthly_budget_usd=model_config.monthly_estimated_budget_usd,
            )
            if model_config.monthly_estimated_budget_usd is not None
            else None
        )
        model_client = GeminiClient(
            model_config,
            rate_limiter=rate_limiter,
            monthly_budget=monthly_budget,
            model_requests_per_minute=rate_limit_config.model_requests_per_minute,
        )
        indexed_count = await KnowledgeBaseIndexer(
            session_factory=session_factory,
            embedding_client=model_client,
        ).index(chunks)
    finally:
        await engine.dispose()

    print(f"Indexed {indexed_count} Alumnx Overview chunks.")
    print("Document ID: alumnx-overview")
    print(f"Document version: {version}")
    print("Set ALUMNX_KB_DOCUMENT_VERSION to this exact value in the API runtime.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch, chunk, embed, and index the Alumnx Overview Google Doc."
    )
    parser.add_argument("--document-url", default=ALUMNX_OVERVIEW_URL)
    arguments = parser.parse_args()
    google_document_id(arguments.document_url)
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(_index(arguments.document_url))


if __name__ == "__main__":
    main()

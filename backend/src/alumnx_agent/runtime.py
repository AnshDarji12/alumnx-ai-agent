from collections.abc import Mapping
import os

from fastapi import FastAPI

from alumnx_agent.agent_factory import create_context_engineering_agent
from alumnx_agent.api import ChatAgent, create_app
from alumnx_agent.context_engineering import (
    ContextEngineeringAgent,
    ConversationMemory,
    KnowledgeRetriever,
)
from alumnx_agent.conversation_store import PostgresConversationStore
from alumnx_agent.database import (
    DatabaseConfig,
    create_database_engine,
    create_session_factory,
)
from alumnx_agent.gemini_client import GeminiClient, GeminiClientConfig
from alumnx_agent.indexer import KnowledgeBaseIndexer
from alumnx_agent.retrieval import PostgresKnowledgeRetriever


def create_configured_app(
    *,
    retriever: KnowledgeRetriever,
    memory: ConversationMemory | None = None,
    environment: Mapping[str, str] | None = None,
    allowed_origins: list[str] | None = None,
) -> FastAPI:
    agent: ChatAgent = create_context_engineering_agent(
        retriever=retriever,
        memory=memory,
        environment=environment,
    )
    return create_app(agent=agent, allowed_origins=allowed_origins)


def create_database_backed_app(
    *,
    environment: Mapping[str, str] | None = None,
    memory: ConversationMemory | None = None,
    allowed_origins: list[str] | None = None,
) -> FastAPI:
    settings = os.environ if environment is None else environment
    model_config = GeminiClientConfig.from_environment(settings)
    if model_config is None:
        raise RuntimeError(
            "GEMINI_FDE_TALENT_HUNT_KEY is required to configure the agent."
        )

    database_config = DatabaseConfig.from_environment(settings)
    document_version = settings.get("ALUMNX_KB_DOCUMENT_VERSION", "").strip()
    if not document_version:
        raise RuntimeError(
            "ALUMNX_KB_DOCUMENT_VERSION is required to configure Knowledge "
            "Base retrieval."
        )
    document_id = settings.get(
        "ALUMNX_KB_DOCUMENT_ID",
        "alumnx-overview",
    ).strip()
    if not document_id:
        raise ValueError("ALUMNX_KB_DOCUMENT_ID must not be empty.")

    model_client = GeminiClient(model_config)
    engine = create_database_engine(database_config)
    session_factory = create_session_factory(engine)
    conversation_store = PostgresConversationStore(
        session_factory=session_factory,
    )
    retriever = PostgresKnowledgeRetriever(
        session_factory=session_factory,
        embedding_client=model_client,
        document_id=document_id,
        document_version=document_version,
    )
    agent: ChatAgent = ContextEngineeringAgent(
        retriever=retriever,
        model_client=model_client,
        memory=memory if memory is not None else conversation_store,
    )
    app = create_app(
        agent=agent,
        allowed_origins=allowed_origins,
        conversation_repository=conversation_store,
    )
    app.state.database_engine = engine
    app.state.conversation_store = conversation_store
    app.state.knowledge_indexer = KnowledgeBaseIndexer(
        session_factory=session_factory,
        embedding_client=model_client,
    )
    app.add_event_handler("shutdown", engine.dispose)
    return app

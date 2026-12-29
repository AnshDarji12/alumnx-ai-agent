from typing import Mapping

from fastapi import FastAPI

from alumnx_agent.agent_factory import create_context_engineering_agent
from alumnx_agent.api import ChatAgent, create_app
from alumnx_agent.context_engineering import ConversationMemory, KnowledgeRetriever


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

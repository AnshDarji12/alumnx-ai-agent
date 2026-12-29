from typing import Mapping

from alumnx_agent.context_engineering import (
    ContextEngineeringAgent,
    ConversationMemory,
    KnowledgeRetriever,
)
from alumnx_agent.gateway import GeminiGateway, GeminiGatewayConfig


def create_context_engineering_agent(
    *,
    retriever: KnowledgeRetriever,
    memory: ConversationMemory | None = None,
    environment: Mapping[str, str] | None = None,
) -> ContextEngineeringAgent:
    config = GeminiGatewayConfig.from_environment(environment)
    if config is None:
        raise RuntimeError("GEMINI_API_KEY is required to configure the agent.")
    gateway = GeminiGateway(config)
    return ContextEngineeringAgent(
        retriever=retriever,
        gateway=gateway,
        memory=memory,
    )

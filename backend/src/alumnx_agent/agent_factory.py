from typing import Mapping

from alumnx_agent.context_engineering import (
    ContextEngineeringAgent,
    ConversationMemory,
    KnowledgeRetriever,
)
from alumnx_agent.gemini_client import GeminiClient, GeminiClientConfig


def create_context_engineering_agent(
    *,
    retriever: KnowledgeRetriever,
    memory: ConversationMemory | None = None,
    environment: Mapping[str, str] | None = None,
) -> ContextEngineeringAgent:
    config = GeminiClientConfig.from_environment(environment)
    if config is None:
        raise RuntimeError(
            "GEMINI_FDE_TALENT_HUNT_KEY is required to configure the agent."
        )
    model_client = GeminiClient(config)
    return ContextEngineeringAgent(
        retriever=retriever,
        model_client=model_client,
        memory=memory,
    )

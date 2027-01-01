from typing import Mapping

from alumnx_agent.agents.context_engineering import (
    AnalyticsRecorder,
    ContextEngineeringAgent,
    ConversationMemory,
    FeedbackRecorder,
    KnowledgeRetriever,
)
from alumnx_agent.integrations.gemini_client import GeminiClient, GeminiClientConfig


def create_context_engineering_agent(
    *,
    retriever: KnowledgeRetriever,
    memory: ConversationMemory | None = None,
    feedback_recorder: FeedbackRecorder | None = None,
    analytics_recorder: AnalyticsRecorder | None = None,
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
        feedback_recorder=feedback_recorder,
        analytics_recorder=analytics_recorder,
    )

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from alumnx_agent.api import (
    ChatReply,
    ChatUsage,
    ConversationMessage,
    ConversationUsage,
    ConversationUsageStage,
    create_app,
)


class FakeAgent:
    async def reply(self, message: str, conversation_id: str | None) -> ChatReply:
        assert message == "What programs do you offer?"
        return ChatReply(
            conversation_id=conversation_id or str(uuid4()),
            answer="The Knowledge Base lists the available programs.",
            sources=["kb:programs"],
            usage=ChatUsage(
                model="gemini-3.5-flash-lite",
                stage="answer_generation",
                input_tokens=100,
                output_tokens=25,
                estimated_cost_usd=0.00005,
            ),
        )


class FakeConversationRepository:
    def __init__(self) -> None:
        self.messages: list[ConversationMessage] | None = None
        self.summary = ConversationUsage(
            conversation_id="00000000-0000-0000-0000-000000000001",
            input_tokens=100,
            output_tokens=25,
            estimated_cost_usd=0.00005,
            stages=[
                ConversationUsageStage(
                    model="gemini-3.5-flash-lite",
                    stage="answer_generation",
                    requests=1,
                    input_tokens=100,
                    output_tokens=25,
                    estimated_cost_usd=0.00005,
                )
            ],
        )

    async def get_conversation_usage(self, conversation_id: str) -> ConversationUsage:
        return self.summary.model_copy(update={"conversation_id": conversation_id})

    async def get_conversation_messages(
        self,
        conversation_id: str,
    ) -> list[ConversationMessage] | None:
        return self.messages


def test_health_endpoint_reports_service_status() -> None:
    client = TestClient(create_app())

    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_uses_agent_and_returns_grounding_sources() -> None:
    client = TestClient(create_app(agent=FakeAgent()))

    response = client.post(
        "/api/v1/chat",
        json={"message": "What programs do you offer?"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"] == "The Knowledge Base lists the available programs."
    assert payload["sources"] == ["kb:programs"]
    assert payload["usage"]["input_tokens"] == 100
    assert payload["usage"]["stage"] == "answer_generation"
    assert payload["conversation_id"]
    assert payload["conversation_usage"] is None


def test_chat_returns_conversation_totals() -> None:
    repository = FakeConversationRepository()
    client = TestClient(
        create_app(agent=FakeAgent(), conversation_repository=repository)
    )

    response = client.post(
        "/api/v1/chat",
        json={"message": "What programs do you offer?"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["conversation_usage"]["input_tokens"] == 100
    assert payload["conversation_usage"]["output_tokens"] == 25
    assert payload["conversation_usage"]["stages"][0]["stage"] == "answer_generation"


def test_chat_without_model_usage_still_returns_existing_conversation_totals() -> None:
    class NoUsageAgent:
        async def reply(self, message: str, conversation_id: str | None) -> ChatReply:
            return ChatReply(
                conversation_id=conversation_id or str(uuid4()),
                answer="I couldn't find that information in the KB.",
                usage=None,
            )

    repository = FakeConversationRepository()
    client = TestClient(
        create_app(agent=NoUsageAgent(), conversation_repository=repository)
    )

    response = client.post(
        "/api/v1/chat",
        json={"message": "Not in the KB"},
    )

    assert response.status_code == 200
    assert response.json()["conversation_usage"]["input_tokens"] == 100


def test_conversation_history_returns_saved_messages_and_usage() -> None:
    conversation_id = "00000000-0000-0000-0000-000000000001"
    repository = FakeConversationRepository()
    repository.messages = [
        ConversationMessage(role="user", content="Tell me about Alumnx."),
        ConversationMessage(
            role="assistant",
            content="Alumnx runs programs [kb:programs].",
            sources=["kb:programs"],
            usage=ChatUsage(
                model="gemini-3.5-flash-lite",
                stage="answer_generation",
                input_tokens=100,
                output_tokens=25,
                estimated_cost_usd=0.00005,
            ),
        ),
    ]
    client = TestClient(
        create_app(agent=FakeAgent(), conversation_repository=repository)
    )

    response = client.get(f"/api/v1/conversations/{conversation_id}")

    assert response.status_code == 200
    payload = response.json()
    assert payload["conversation_id"] == conversation_id
    assert [message["role"] for message in payload["messages"]] == [
        "user",
        "assistant",
    ]
    assert payload["messages"][1]["sources"] == ["kb:programs"]
    assert payload["messages"][1]["usage"]["input_tokens"] == 100


def test_conversation_history_is_unavailable_without_repository() -> None:
    client = TestClient(create_app(agent=FakeAgent()))

    response = client.get(
        "/api/v1/conversations/00000000-0000-0000-0000-000000000001"
    )

    assert response.status_code == 503


def test_conversation_history_returns_not_found_for_unknown_id() -> None:
    client = TestClient(
        create_app(
            agent=FakeAgent(),
            conversation_repository=FakeConversationRepository(),
        )
    )

    response = client.get(
        "/api/v1/conversations/00000000-0000-0000-0000-000000000001"
    )

    assert response.status_code == 404


def test_chat_rejects_non_uuid_conversation_id() -> None:
    client = TestClient(create_app(agent=FakeAgent()))

    response = client.post(
        "/api/v1/chat",
        json={
            "message": "What programs do you offer?",
            "conversation_id": "not-a-uuid",
        },
    )

    assert response.status_code == 422


def test_chat_rejects_blank_messages() -> None:
    client = TestClient(create_app(agent=FakeAgent()))

    response = client.post("/api/v1/chat", json={"message": "   "})

    assert response.status_code == 422


def test_chat_fails_explicitly_when_agent_is_not_configured() -> None:
    client = TestClient(create_app())

    response = client.post(
        "/api/v1/chat",
        json={"message": "What programs do you offer?"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "The agent is not configured."

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from alumnx_agent.api import ChatReply, ChatUsage, create_app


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

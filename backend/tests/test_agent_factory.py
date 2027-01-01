import pytest
from fastapi.testclient import TestClient

from alumnx_agent.agent_factory import create_context_engineering_agent
from alumnx_agent.security.auth import UserPrincipal
from alumnx_agent.agents.context_engineering import ContextEngineeringAgent, Evidence
from alumnx_agent.main import create_application, parse_allowed_origins
from alumnx_agent.runtime import create_configured_app


class EmptyRetriever:
    async def retrieve(self, query: str, *, limit: int) -> list[Evidence]:
        return []


class FakeAuthenticator:
    async def authenticate(self, token: str) -> UserPrincipal:
        assert token == "test-token"
        return UserPrincipal(subject="test-user")


def test_allowed_origins_parse_exact_comma_separated_origins() -> None:
    assert parse_allowed_origins(
        " https://alumnx.example, https://preview.example "
    ) == ["https://alumnx.example", "https://preview.example"]
    assert parse_allowed_origins("") is None


def test_main_keeps_unconfigured_api_explicitly_unconfigured() -> None:
    client = TestClient(create_application({}))

    response = client.post(
        "/api/v1/chat",
        json={"message": "What programs do you offer?"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "The agent is not configured."


def test_main_does_not_fall_back_when_database_configuration_is_partial() -> None:
    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        create_application(
            {"GEMINI_FDE_TALENT_HUNT_KEY": "test-key"}
        )


def test_agent_factory_requires_a_gemini_key() -> None:
    with pytest.raises(RuntimeError, match="GEMINI_FDE_TALENT_HUNT_KEY"):
        create_context_engineering_agent(
            retriever=EmptyRetriever(),
            environment={},
        )


def test_agent_factory_builds_context_agent_from_environment() -> None:
    agent = create_context_engineering_agent(
        retriever=EmptyRetriever(),
        environment={"GEMINI_FDE_TALENT_HUNT_KEY": "test-key"},
    )

    assert isinstance(agent, ContextEngineeringAgent)


def test_configured_app_connects_api_to_context_harness() -> None:
    client = TestClient(
        create_configured_app(
            retriever=EmptyRetriever(),
            environment={"GEMINI_FDE_TALENT_HUNT_KEY": "test-key"},
            authenticator=FakeAuthenticator(),
        )
    )

    response = client.post(
        "/api/v1/chat",
        json={"message": "What programs do you offer?"},
        headers={"Authorization": "Bearer test-token"},
    )

    assert response.status_code == 200
    assert "couldn't find" in response.json()["answer"].lower()
    assert response.json()["usage"] is None

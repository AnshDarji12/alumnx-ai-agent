import asyncio
from urllib.parse import parse_qs

import httpx
import pytest

from alumnx_agent.security.auth import AuthenticationError, UserPrincipal
from alumnx_agent.integrations.google_oauth import (
    GoogleAuthorizationCodeExchanger,
    GoogleAuthorizationError,
    GoogleOAuthConfig,
)


class FakeIdTokenAuthenticator:
    def __init__(self, *, reject: bool = False) -> None:
        self.reject = reject
        self.tokens: list[str] = []

    async def authenticate(self, token: str) -> UserPrincipal:
        self.tokens.append(token)
        if self.reject:
            raise AuthenticationError("invalid test token")
        return UserPrincipal(subject="google-subject", display_name="Test User")


def test_google_code_exchange_uses_backend_secret_and_verifies_id_token() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={"id_token": "signed-id-token", "expires_in": 3600},
        )

    transport = httpx.MockTransport(handler)
    authenticator = FakeIdTokenAuthenticator()
    exchanger = GoogleAuthorizationCodeExchanger(
        GoogleOAuthConfig("client-id", "server-secret"),
        authenticator,
        client_factory=lambda **kwargs: httpx.AsyncClient(
            transport=transport,
            **kwargs,
        ),
    )

    result = asyncio.run(
        exchanger.exchange(
            "one-time-code",
            "http://localhost:3000",
        )
    )

    assert result.id_token == "signed-id-token"
    assert result.subject == "google-subject"
    assert result.display_name == "Test User"
    assert result.expires_in == 3600
    assert authenticator.tokens == ["signed-id-token"]
    assert requests[0].url == "https://oauth2.googleapis.com/token"
    assert parse_qs(requests[0].content.decode()) == {
        "grant_type": ["authorization_code"],
        "code": ["one-time-code"],
        "client_id": ["client-id"],
        "client_secret": ["server-secret"],
        "redirect_uri": ["http://localhost:3000"],
    }


def test_google_code_exchange_rejects_an_invalid_id_token() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={"id_token": "invalid-id-token", "expires_in": 3600},
        )
    )
    exchanger = GoogleAuthorizationCodeExchanger(
        GoogleOAuthConfig("client-id", "server-secret"),
        FakeIdTokenAuthenticator(reject=True),
        client_factory=lambda **kwargs: httpx.AsyncClient(
            transport=transport,
            **kwargs,
        ),
    )

    with pytest.raises(GoogleAuthorizationError) as error:
        asyncio.run(exchanger.exchange("one-time-code", "http://localhost:3000"))
    assert error.value.code == "invalid_id_token_invalid_token"


def test_google_code_exchange_does_not_expose_provider_error_response() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            400,
            json={"error": "invalid_grant", "error_description": "sensitive detail"},
        )
    )
    exchanger = GoogleAuthorizationCodeExchanger(
        GoogleOAuthConfig("client-id", "server-secret"),
        FakeIdTokenAuthenticator(),
        client_factory=lambda **kwargs: httpx.AsyncClient(
            transport=transport,
            **kwargs,
        ),
    )

    with pytest.raises(GoogleAuthorizationError) as error:
        asyncio.run(exchanger.exchange("one-time-code", "http://localhost:3000"))

    assert error.value.code == "invalid_grant"
    assert "sensitive detail" not in str(error.value)


def test_google_oauth_config_requires_a_backend_client_secret() -> None:
    with pytest.raises(RuntimeError, match="GOOGLE_OIDC_CLIENT_SECRET"):
        GoogleOAuthConfig.from_environment({"OIDC_AUDIENCE": "client-id"})

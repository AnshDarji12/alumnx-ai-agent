from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import os
from typing import Protocol

import httpx

from alumnx_agent.security.auth import (
    AuthenticationError,
    IdentityProviderUnavailable,
    UserPrincipal,
)

_GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"


class GoogleAuthorizationError(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__("Google rejected the authorization code.")
        self.code = code


class GoogleProviderUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class GoogleOAuthConfig:
    client_id: str
    client_secret: str = field(repr=False)

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str] | None = None,
    ) -> "GoogleOAuthConfig":
        settings = os.environ if environment is None else environment
        client_id = settings.get("OIDC_AUDIENCE", "").strip()
        client_secret = settings.get("GOOGLE_OIDC_CLIENT_SECRET", "").strip()
        if not client_id:
            raise RuntimeError("OIDC_AUDIENCE is required for Google sign-in.")
        if not client_secret:
            raise RuntimeError(
                "GOOGLE_OIDC_CLIENT_SECRET is required for Google sign-in."
            )
        return cls(client_id=client_id, client_secret=client_secret)


@dataclass(frozen=True)
class GoogleSignInResult:
    id_token: str = field(repr=False)
    subject: str
    display_name: str | None
    expires_in: int


class IdTokenAuthenticator(Protocol):
    async def authenticate(self, token: str) -> UserPrincipal: ...


class AuthorizationCodeExchanger(Protocol):
    async def exchange(
        self,
        code: str,
        redirect_uri: str,
    ) -> GoogleSignInResult: ...


class GoogleAuthorizationCodeExchanger:
    def __init__(
        self,
        config: GoogleOAuthConfig,
        id_token_authenticator: IdTokenAuthenticator,
        *,
        client_factory: Callable[..., httpx.AsyncClient] = httpx.AsyncClient,
    ) -> None:
        self._config = config
        self._id_token_authenticator = id_token_authenticator
        self._client_factory = client_factory

    async def exchange(
        self,
        code: str,
        redirect_uri: str,
    ) -> GoogleSignInResult:
        try:
            async with self._client_factory(timeout=httpx.Timeout(8.0)) as client:
                response = await client.post(
                    _GOOGLE_TOKEN_ENDPOINT,
                    data={
                        "grant_type": "authorization_code",
                        "code": code,
                        "client_id": self._config.client_id,
                        "client_secret": self._config.client_secret,
                        "redirect_uri": redirect_uri,
                    },
                )
        except httpx.HTTPError as error:
            raise GoogleProviderUnavailable(
                "Google's token service could not be reached."
            ) from error

        if response.status_code == 429 or response.status_code >= 500:
            raise GoogleProviderUnavailable(
                "Google's token service is temporarily unavailable."
            )
        if response.status_code != 200:
            try:
                error_payload = response.json()
            except ValueError:
                error_payload = None
            provider_error = (
                error_payload.get("error")
                if isinstance(error_payload, dict)
                else None
            )
            allowed_errors = {
                "access_denied",
                "invalid_client",
                "invalid_grant",
                "invalid_request",
                "invalid_scope",
                "redirect_uri_mismatch",
                "unauthorized_client",
            }
            code = (
                provider_error
                if isinstance(provider_error, str)
                and provider_error in allowed_errors
                else "provider_rejected"
            )
            raise GoogleAuthorizationError(code)
        try:
            payload = response.json()
        except ValueError as error:
            raise GoogleProviderUnavailable(
                "Google returned an invalid token response."
            ) from error
        if not isinstance(payload, dict):
            raise GoogleProviderUnavailable(
                "Google returned an invalid token response."
            )

        id_token = payload.get("id_token")
        expires_in = payload.get("expires_in")
        if (
            not isinstance(id_token, str)
            or not id_token
            or type(expires_in) is not int
            or expires_in <= 0
        ):
            raise GoogleProviderUnavailable(
                "Google's token response did not contain a valid sign-in session."
            )

        try:
            principal = await self._id_token_authenticator.authenticate(id_token)
        except AuthenticationError as error:
            raise GoogleAuthorizationError(
                f"invalid_id_token_{error.code}"
            ) from error
        except IdentityProviderUnavailable as error:
            raise GoogleProviderUnavailable(
                "Google's identity keys could not be reached."
            ) from error

        return GoogleSignInResult(
            id_token=id_token,
            subject=principal.subject,
            display_name=principal.display_name,
            expires_in=expires_in,
        )

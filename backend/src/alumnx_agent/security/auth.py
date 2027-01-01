import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
import os
from typing import Any, Protocol
from urllib.parse import urlsplit

import jwt
from jwt import PyJWKClient
from jwt.exceptions import PyJWKClientConnectionError, PyJWKClientError
from jwt.exceptions import (
    ExpiredSignatureError,
    ImmatureSignatureError,
    InvalidAudienceError,
    InvalidIssuedAtError,
    InvalidIssuerError,
    InvalidSignatureError,
    MissingRequiredClaimError,
    PyJWTError,
)


class AuthenticationError(RuntimeError):
    def __init__(self, message: str, *, code: str = "invalid_token") -> None:
        super().__init__(message)
        self.code = code


def _jwt_failure_code(error: PyJWTError) -> str:
    if isinstance(error, ExpiredSignatureError):
        return "expired"
    if isinstance(error, InvalidAudienceError):
        return "audience"
    if isinstance(error, InvalidIssuerError):
        return "issuer"
    if isinstance(error, InvalidSignatureError):
        return "signature"
    if isinstance(error, MissingRequiredClaimError):
        return "missing_claim"
    if isinstance(error, ImmatureSignatureError):
        return "not_yet_valid"
    if isinstance(error, InvalidIssuedAtError):
        return "invalid_issued_at"
    return "claims"


class IdentityProviderUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class UserPrincipal:
    subject: str
    display_name: str | None = None
    verified_email: str | None = None


class BearerAuthenticator(Protocol):
    async def authenticate(self, token: str) -> UserPrincipal: ...


class SigningKey(Protocol):
    key: Any


class JwksClient(Protocol):
    def get_signing_key_from_jwt(self, token: str) -> SigningKey: ...


@dataclass(frozen=True)
class OidcConfig:
    issuer: str
    audience: str
    jwks_url: str

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str] | None = None,
    ) -> "OidcConfig | None":
        settings = os.environ if environment is None else environment
        issuer = settings.get("OIDC_ISSUER", "").strip()
        audience = settings.get("OIDC_AUDIENCE", "").strip()
        jwks_url = settings.get("OIDC_JWKS_URL", "").strip()
        if not issuer and not audience and not jwks_url:
            return None
        if not issuer or not audience or not jwks_url:
            raise RuntimeError(
                "OIDC_ISSUER, OIDC_AUDIENCE, and OIDC_JWKS_URL must be "
                "configured together."
            )
        return cls(issuer=issuer, audience=audience, jwks_url=jwks_url)

    def __post_init__(self) -> None:
        issuer_url = urlsplit(self.issuer)
        jwks_url = urlsplit(self.jwks_url)
        if (
            issuer_url.scheme != "https"
            or not issuer_url.netloc
            or issuer_url.username
            or issuer_url.password
            or issuer_url.query
            or issuer_url.fragment
        ):
            raise ValueError("OIDC issuer must be a valid HTTPS URL.")
        if (
            jwks_url.scheme != "https"
            or not jwks_url.netloc
            or jwks_url.username
            or jwks_url.password
            or jwks_url.query
            or jwks_url.fragment
        ):
            raise ValueError("OIDC JWKS URL must be a valid HTTPS URL.")
        if not self.audience.strip():
            raise ValueError("OIDC audience must not be empty.")


class OidcBearerAuthenticator:
    def __init__(
        self,
        config: OidcConfig,
        *,
        jwks_client: JwksClient | None = None,
    ) -> None:
        self._config = config
        self._jwks_client = jwks_client or PyJWKClient(
            config.jwks_url,
            cache_jwk_set=True,
            lifespan=300,
            timeout=5,
        )

    async def authenticate(self, token: str) -> UserPrincipal:
        if not token.strip():
            raise AuthenticationError(
                "A bearer token is required.",
                code="missing_token",
            )
        try:
            signing_key = await asyncio.to_thread(
                self._jwks_client.get_signing_key_from_jwt,
                token,
            )
        except PyJWKClientConnectionError as error:
            raise IdentityProviderUnavailable(
                "The identity provider could not be reached."
            ) from error
        except PyJWKClientError as error:
            raise AuthenticationError(
                "The bearer token is invalid.",
                code="signing_key",
            ) from error

        try:
            claims = jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256", "RS384", "RS512", "ES256", "ES384"],
                audience=self._config.audience,
                issuer=self._config.issuer,
                leeway=60,
                options={
                    "require": ["exp", "iat", "iss", "aud", "sub"],
                },
            )
        except PyJWTError as error:
            raise AuthenticationError(
                "The bearer token is invalid.",
                code=_jwt_failure_code(error),
            ) from error

        subject = claims.get("sub")
        if not isinstance(subject, str) or not subject.strip() or len(subject) > 255:
            raise AuthenticationError(
                "The bearer token has an invalid subject.",
                code="subject",
            )
        name = claims.get("name")
        display_name = (
            name.strip()
            if isinstance(name, str) and name.strip() and len(name) <= 200
            else None
        )
        email = claims.get("email")
        verified_email = (
            email.strip().casefold()
            if (
                isinstance(email, str)
                and email.strip()
                and claims.get("email_verified") is True
            )
            else None
        )
        return UserPrincipal(
            subject=subject,
            display_name=display_name,
            verified_email=verified_email,
        )

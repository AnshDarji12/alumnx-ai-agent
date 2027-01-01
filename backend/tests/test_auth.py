import asyncio
from dataclasses import dataclass
import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from alumnx_agent.security.auth import (
    AuthenticationError,
    OidcBearerAuthenticator,
    OidcConfig,
)


@dataclass(frozen=True)
class FakeSigningKey:
    key: object


class FakeJwksClient:
    def __init__(self, key: object) -> None:
        self.key = key

    def get_signing_key_from_jwt(self, token: str) -> FakeSigningKey:
        return FakeSigningKey(self.key)


def signed_token(
    private_key: object,
    *,
    subject: str = "candidate-17",
    email: str | None = None,
    email_verified: bool | None = None,
    issuer: str = "https://identity.example.test/",
    audience: str = "alumnx-api",
    issued_at: int | None = None,
    not_before: int | None = None,
    expiration: int = 2_000_000_000,
) -> str:
    claims: dict[str, object] = {
        "sub": subject,
        "iss": issuer,
        "aud": audience,
        "iat": int(time.time()) if issued_at is None else issued_at,
        "exp": expiration,
    }
    if email is not None:
        claims["email"] = email
    if email_verified is not None:
        claims["email_verified"] = email_verified
    if not_before is not None:
        claims["nbf"] = not_before
    return jwt.encode(
        claims,
        private_key,
        algorithm="RS256",
        headers={"kid": "test-key"},
    )


def test_oidc_authenticator_verifies_signature_issuer_audience_and_subject() -> None:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    config = OidcConfig(
        issuer="https://identity.example.test/",
        audience="alumnx-api",
        jwks_url="https://identity.example.test/.well-known/jwks.json",
    )
    authenticator = OidcBearerAuthenticator(
        config,
        jwks_client=FakeJwksClient(private_key.public_key()),
    )

    principal = asyncio.run(
        authenticator.authenticate(
            signed_token(private_key, subject="candidate-17")
        )
    )

    assert principal.subject == "candidate-17"


def test_oidc_authenticator_returns_only_verified_normalized_email() -> None:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    authenticator = OidcBearerAuthenticator(
        OidcConfig(
            issuer="https://identity.example.test/",
            audience="alumnx-api",
            jwks_url="https://identity.example.test/.well-known/jwks.json",
        ),
        jwks_client=FakeJwksClient(private_key.public_key()),
    )

    principal = asyncio.run(
        authenticator.authenticate(
            signed_token(
                private_key,
                email="AnshDarji96@Gmail.com",
                email_verified=True,
            )
        )
    )
    unverified_principal = asyncio.run(
        authenticator.authenticate(
            signed_token(
                private_key,
                email="anshdarji96@gmail.com",
                email_verified=False,
            )
        )
    )

    assert principal.verified_email == "anshdarji96@gmail.com"
    assert unverified_principal.verified_email is None


def test_oidc_authenticator_allows_small_provider_clock_skew() -> None:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    authenticator = OidcBearerAuthenticator(
        OidcConfig(
            issuer="https://identity.example.test/",
            audience="alumnx-api",
            jwks_url="https://identity.example.test/.well-known/jwks.json",
        ),
        jwks_client=FakeJwksClient(private_key.public_key()),
    )

    principal = asyncio.run(
        authenticator.authenticate(
            signed_token(private_key, issued_at=int(time.time()) + 30)
        )
    )

    assert principal.subject == "candidate-17"


@pytest.mark.parametrize(
    ("claims", "error_code"),
    [
        ({"issuer": "https://attacker.example.test/"}, "issuer"),
        ({"audience": "another-api"}, "audience"),
        ({"not_before": int(time.time()) + 120}, "not_yet_valid"),
        ({"expiration": 1_000_000_000}, "expired"),
        ({"subject": ""}, "subject"),
    ],
)
def test_oidc_authenticator_rejects_invalid_claims(
    claims: dict[str, object],
    error_code: str,
) -> None:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    authenticator = OidcBearerAuthenticator(
        OidcConfig(
            issuer="https://identity.example.test/",
            audience="alumnx-api",
            jwks_url="https://identity.example.test/.well-known/jwks.json",
        ),
        jwks_client=FakeJwksClient(private_key.public_key()),
    )

    with pytest.raises(AuthenticationError) as error:
        asyncio.run(authenticator.authenticate(signed_token(private_key, **claims)))
    assert error.value.code == error_code


def test_oidc_config_requires_https_jwks_and_nonempty_audience() -> None:
    with pytest.raises(ValueError, match="HTTPS"):
        OidcConfig(
            issuer="https://identity.example.test/",
            audience="alumnx-api",
            jwks_url="http://identity.example.test/keys",
        )

    with pytest.raises(ValueError, match="audience"):
        OidcConfig(
            issuer="https://identity.example.test/",
            audience=" ",
            jwks_url="https://identity.example.test/keys",
        )

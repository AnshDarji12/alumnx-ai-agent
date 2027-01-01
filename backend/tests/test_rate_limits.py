import asyncio

import pytest
from sqlalchemy.dialects import postgresql

from alumnx_agent.rate_limiting.rate_limits import PostgresRateLimiter, RateLimitConfig


class FakeResult:
    def __init__(self, value: int) -> None:
        self.value = value

    def scalar_one(self) -> int:
        return self.value


class FakeSession:
    def __init__(self, value: int) -> None:
        self.value = value
        self.statement: object | None = None
        self.committed = False

    async def __aenter__(self) -> "FakeSession":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def execute(self, statement: object) -> FakeResult:
        self.statement = statement
        return FakeResult(self.value)

    async def commit(self) -> None:
        self.committed = True


def test_postgres_rate_limiter_rejects_over_limit_and_returns_retry_window() -> None:
    session = FakeSession(value=4)
    limiter = PostgresRateLimiter(
        session_factory=lambda: session,  # type: ignore[arg-type]
        config=RateLimitConfig(hmac_key="s" * 32),
    )

    decision = asyncio.run(
        limiter.consume("api", "candidate-subject", limit=3, window_seconds=60)
    )

    assert not decision.allowed
    assert decision.count == 4
    assert 1 <= decision.retry_after_seconds <= 60
    assert session.committed


def test_rate_limit_upsert_is_shared_and_does_not_store_raw_subject() -> None:
    session = FakeSession(value=1)
    limiter = PostgresRateLimiter(
        session_factory=lambda: session,  # type: ignore[arg-type]
        config=RateLimitConfig(hmac_key="s" * 32),
    )

    asyncio.run(
        limiter.consume("api", "candidate-subject", limit=3, window_seconds=60)
    )

    compiled = session.statement.compile(dialect=postgresql.dialect())
    assert "ON CONFLICT" in str(compiled).upper()
    assert "CASE" in str(compiled).upper()
    assert "candidate-subject" not in repr(compiled.params)
    assert len(compiled.params["bucket_hash"]) == 64


def test_rate_limit_config_requires_a_strong_hashing_key() -> None:
    with pytest.raises(ValueError, match="32 bytes"):
        RateLimitConfig(hmac_key="too-short")


def test_rate_limit_config_caps_model_rate_at_provider_limit() -> None:
    with pytest.raises(ValueError, match="30"):
        RateLimitConfig(
            hmac_key="s" * 32,
            model_requests_per_minute=31,
        )


def test_rate_limit_config_loads_settings_and_rejects_partial_secret() -> None:
    config = RateLimitConfig.from_environment(
        {
            "RATE_LIMIT_HMAC_KEY": "s" * 32,
            "API_REQUESTS_PER_MINUTE": "12",
            "FDE_MODEL_REQUESTS_PER_MINUTE": "24",
        }
    )

    assert config.api_requests_per_minute == 12
    assert config.model_requests_per_minute == 24
    with pytest.raises(RuntimeError, match="RATE_LIMIT_HMAC_KEY"):
        RateLimitConfig.from_environment({})

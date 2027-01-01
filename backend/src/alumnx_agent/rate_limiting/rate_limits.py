from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import hmac
import math
import os
import time

from sqlalchemy import case, func
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from alumnx_agent.persistence.db_models import RateLimitBucket
from alumnx_agent.rate_limiting.rate_limit_types import RateLimitDecision


@dataclass(frozen=True)
class RateLimitConfig:
    hmac_key: str = field(repr=False)
    api_requests_per_minute: int = 20
    model_requests_per_minute: int = 25

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str] | None = None,
    ) -> "RateLimitConfig":
        settings = os.environ if environment is None else environment
        hmac_key = settings.get("RATE_LIMIT_HMAC_KEY", "").strip()
        if not hmac_key:
            raise RuntimeError(
                "RATE_LIMIT_HMAC_KEY is required for shared rate limiting."
            )
        return cls(
            hmac_key=hmac_key,
            api_requests_per_minute=_read_positive_integer(
                settings,
                "API_REQUESTS_PER_MINUTE",
                20,
            ),
            model_requests_per_minute=_read_positive_integer(
                settings,
                "FDE_MODEL_REQUESTS_PER_MINUTE",
                25,
            ),
        )

    def __post_init__(self) -> None:
        if len(self.hmac_key.encode("utf-8")) < 32:
            raise ValueError("RATE_LIMIT_HMAC_KEY must contain at least 32 bytes.")
        if self.api_requests_per_minute < 1:
            raise ValueError("API request limit must be positive.")
        if not 1 <= self.model_requests_per_minute <= 30:
            raise ValueError(
                "FDE model requests per minute must be between 1 and 30."
            )


class PostgresRateLimiter:
    def __init__(
        self,
        *,
        session_factory: Callable[[], AsyncSession],
        config: RateLimitConfig,
    ) -> None:
        self._session_factory = session_factory
        self._config = config

    async def consume(
        self,
        namespace: str,
        identity: str,
        *,
        limit: int,
        window_seconds: int,
    ) -> RateLimitDecision:
        if not namespace.strip() or not identity.strip():
            raise ValueError("Rate-limit namespace and identity must not be empty.")
        if limit < 1 or window_seconds < 1:
            raise ValueError("Rate limit and window must be positive.")

        now = time.time()
        window_start_epoch = math.floor(now / window_seconds) * window_seconds
        window_start = datetime.fromtimestamp(window_start_epoch, timezone.utc)
        bucket_hash = hmac.new(
            self._config.hmac_key.encode("utf-8"),
            f"{namespace}\0{identity}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

        table = RateLimitBucket.__table__
        statement = insert(RateLimitBucket).values(
            bucket_hash=bucket_hash,
            window_start=window_start,
            request_count=1,
        )
        same_window = table.c.window_start == statement.excluded.window_start
        statement = statement.on_conflict_do_update(
            index_elements=[table.c.bucket_hash],
            set_={
                "window_start": case(
                    (same_window, table.c.window_start),
                    else_=statement.excluded.window_start,
                ),
                "request_count": case(
                    (same_window, table.c.request_count + 1),
                    else_=1,
                ),
                "last_used_at": func.now(),
            },
        ).returning(table.c.request_count)

        async with self._session_factory() as session:
            result = await session.execute(statement)
            count = result.scalar_one()
            await session.commit()

        retry_after = max(
            1,
            math.ceil(window_start_epoch + window_seconds - time.time()),
        )
        return RateLimitDecision(
            allowed=count <= limit,
            count=count,
            retry_after_seconds=retry_after,
        )


def _read_positive_integer(
    settings: Mapping[str, str],
    name: str,
    default: int,
) -> int:
    value = settings.get(name, str(default)).strip()
    try:
        parsed = int(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive integer.") from error
    if parsed < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return parsed

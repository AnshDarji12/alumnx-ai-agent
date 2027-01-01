from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    count: int
    retry_after_seconds: int


class SharedRateLimiter(Protocol):
    async def consume(
        self,
        namespace: str,
        identity: str,
        *,
        limit: int,
        window_seconds: int,
    ) -> RateLimitDecision: ...


class RateLimitExceeded(RuntimeError):
    def __init__(self, retry_after_seconds: int) -> None:
        super().__init__("The request rate limit was exceeded.")
        self.retry_after_seconds = max(1, retry_after_seconds)

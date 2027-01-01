from collections.abc import Sequence
import json
from typing import Protocol

from redis.asyncio import Redis

from alumnx_agent.agents.context_engineering import Evidence


class AsyncRedisClient(Protocol):
    async def get(self, key: str) -> str | None: ...

    async def set(self, key: str, value: str, *, ex: int) -> object: ...

    async def aclose(self) -> None: ...


class RetrievalCacheDataError(ValueError):
    pass


class RedisEvidenceCache:
    def __init__(self, client: AsyncRedisClient) -> None:
        self._client = client

    @classmethod
    def from_url(cls, url: str) -> "RedisEvidenceCache":
        return cls(
            Redis.from_url(
                url,
                decode_responses=True,
                socket_connect_timeout=1,
                socket_timeout=1,
            )
        )

    async def get(self, key: str) -> list[Evidence] | None:
        value = await self._client.get(key)
        if value is None:
            return None
        try:
            entries = json.loads(value)
        except (TypeError, json.JSONDecodeError) as error:
            raise RetrievalCacheDataError(
                "Cached retrieval evidence is not valid JSON."
            ) from error
        if not isinstance(entries, list):
            raise RetrievalCacheDataError(
                "Cached retrieval evidence must be a list."
            )

        evidence: list[Evidence] = []
        for entry in entries:
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("source_id"), str)
                or not isinstance(entry.get("text"), str)
            ):
                raise RetrievalCacheDataError(
                    "Cached retrieval evidence has an invalid entry."
                )
            evidence.append(
                Evidence(source_id=entry["source_id"], text=entry["text"])
            )
        return evidence

    async def set(
        self,
        key: str,
        evidence: Sequence[Evidence],
        *,
        ttl_seconds: int,
    ) -> None:
        value = json.dumps(
            [
                {"source_id": item.source_id, "text": item.text}
                for item in evidence
            ],
            separators=(",", ":"),
        )
        await self._client.set(key, value, ex=ttl_seconds)

    async def close(self) -> None:
        await self._client.aclose()

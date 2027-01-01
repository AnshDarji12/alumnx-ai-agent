from collections.abc import Callable, Sequence
from hashlib import sha256
import logging
from time import perf_counter
from typing import Protocol

from redis.exceptions import RedisError
from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from alumnx_agent.agents.context_engineering import Evidence
from alumnx_agent.persistence.db_models import EMBEDDING_DIMENSIONS, KnowledgeChunk
from alumnx_agent.observability.telemetry import AgentEvent, emit_agent_event
from alumnx_agent.knowledge.retrieval_cache import RetrievalCacheDataError


_CACHE_TTL_SECONDS = 900
_cache_logger = logging.getLogger("alumnx_agent.cache")


class EvidenceCache(Protocol):
    async def get(self, key: str) -> list[Evidence] | None: ...

    async def set(
        self,
        key: str,
        evidence: Sequence[Evidence],
        *,
        ttl_seconds: int,
    ) -> None: ...


class TextEmbedder(Protocol):
    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...


class PostgresKnowledgeRetriever:
    def __init__(
        self,
        *,
        session_factory: Callable[[], AsyncSession],
        embedding_client: TextEmbedder,
        document_id: str,
        document_version: str,
        reciprocal_rank_constant: int = 60,
        cache: EvidenceCache | None = None,
    ) -> None:
        if not document_id.strip():
            raise ValueError("Document ID must not be empty.")
        if not document_version.strip():
            raise ValueError("Document version must not be empty.")
        if reciprocal_rank_constant < 1:
            raise ValueError("Reciprocal rank constant must be positive.")
        self._session_factory = session_factory
        self._embedding_client = embedding_client
        self._document_id = document_id.strip()
        self._document_version = document_version.strip()
        self._reciprocal_rank_constant = reciprocal_rank_constant
        self._cache = cache

    async def retrieve(self, query: str, *, limit: int) -> Sequence[Evidence]:
        if not query.strip():
            raise ValueError("Retrieval query must not be empty.")
        if limit < 1:
            raise ValueError("Retrieval result limit must be positive.")

        started = perf_counter()
        cache_key = self._cache_key(query, limit)
        cache_hit: bool | None = False if self._cache is not None else None
        cache_available = self._cache is not None
        if self._cache is not None:
            try:
                cached_evidence = await self._cache.get(cache_key)
            except (RedisError, RetrievalCacheDataError) as error:
                cache_available = False
                self._log_cache_failure("read", error)
            else:
                cache_hit = cached_evidence is not None
                if cached_evidence is not None:
                    self._emit_retrieval_event(
                        started,
                        cache_hit=True,
                    )
                    return cached_evidence

        embeddings = await self._embedding_client.embed_texts([query])
        if len(embeddings) != 1 or len(embeddings[0]) != EMBEDDING_DIMENSIONS:
            raise RuntimeError(
                "The query embedding must contain exactly "
                f"{EMBEDDING_DIMENSIONS} dimensions."
            )

        vector_results, keyword_results = await self._search(
            query,
            embeddings[0],
            limit,
        )
        ranked_chunks = self._fuse_rankings(vector_results, keyword_results)
        evidence = [
            Evidence(source_id=chunk.source_id, text=chunk.content)
            for chunk in ranked_chunks[:limit]
        ]
        if self._cache is not None and cache_available:
            try:
                await self._cache.set(
                    cache_key,
                    evidence,
                    ttl_seconds=_CACHE_TTL_SECONDS,
                )
            except (RedisError, RetrievalCacheDataError) as error:
                self._log_cache_failure("write", error)
        self._emit_retrieval_event(started, cache_hit=cache_hit)
        return evidence

    def _cache_key(self, query: str, limit: int) -> str:
        digest = sha256(
            "\0".join(
                (
                    self._document_id,
                    self._document_version,
                    str(limit),
                    query,
                )
            ).encode("utf-8")
        ).hexdigest()
        return f"alumnx:kb-retrieval:v1:{digest}"

    @staticmethod
    def _log_cache_failure(action: str, error: Exception) -> None:
        _cache_logger.warning(
            "Knowledge retrieval cache %s failed (%s).",
            action,
            type(error).__name__,
        )
        emit_agent_event(
            AgentEvent(
                stage="knowledge_cache",
                outcome="failure",
                error_code=f"cache_{action}_failed",
            )
        )

    @staticmethod
    def _emit_retrieval_event(
        started: float,
        *,
        cache_hit: bool | None,
    ) -> None:
        emit_agent_event(
            AgentEvent(
                stage="knowledge_retrieval",
                outcome="success",
                duration_ms=round((perf_counter() - started) * 1000, 2),
                cache_hit=cache_hit,
            )
        )

    async def _search(
        self,
        query: str,
        embedding: list[float],
        limit: int,
    ) -> tuple[list[KnowledgeChunk], list[KnowledgeChunk]]:
        filters = (
            KnowledgeChunk.document_id == self._document_id,
            KnowledgeChunk.document_version == self._document_version,
        )
        vector_distance = KnowledgeChunk.embedding.cosine_distance(embedding)
        vector_statement = (
            select(KnowledgeChunk)
            .where(*filters)
            .order_by(vector_distance)
            .limit(limit)
        )

        document_vector = func.to_tsvector("english", KnowledgeChunk.content)
        search_terms = func.plainto_tsquery("english", query)
        keyword_rank = func.ts_rank_cd(document_vector, search_terms)
        keyword_statement = (
            select(KnowledgeChunk)
            .where(*filters, document_vector.op("@@")(search_terms))
            .order_by(desc(keyword_rank))
            .limit(limit)
        )

        async with self._session_factory() as session:
            vector_result = await session.execute(vector_statement)
            keyword_result = await session.execute(keyword_statement)
        return (
            list(vector_result.scalars().all()),
            list(keyword_result.scalars().all()),
        )

    def _fuse_rankings(
        self,
        vector_results: Sequence[KnowledgeChunk],
        keyword_results: Sequence[KnowledgeChunk],
    ) -> list[KnowledgeChunk]:
        scores: dict[str, float] = {}
        chunks_by_source: dict[str, KnowledgeChunk] = {}
        for results in (vector_results, keyword_results):
            for rank, chunk in enumerate(results, start=1):
                source_id = chunk.source_id
                scores[source_id] = scores.get(source_id, 0.0) + (
                    1 / (self._reciprocal_rank_constant + rank)
                )
                chunks_by_source[source_id] = chunk

        ordered_source_ids = sorted(
            scores,
            key=lambda source_id: (-scores[source_id], source_id),
        )
        return [chunks_by_source[source_id] for source_id in ordered_source_ids]

from collections.abc import Callable, Sequence
from typing import Protocol

from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from alumnx_agent.context_engineering import Evidence
from alumnx_agent.db_models import EMBEDDING_DIMENSIONS, KnowledgeChunk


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

    async def retrieve(self, query: str, *, limit: int) -> Sequence[Evidence]:
        if not query.strip():
            raise ValueError("Retrieval query must not be empty.")
        if limit < 1:
            raise ValueError("Retrieval result limit must be positive.")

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
        return [
            Evidence(source_id=chunk.source_id, text=chunk.content)
            for chunk in ranked_chunks[:limit]
        ]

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

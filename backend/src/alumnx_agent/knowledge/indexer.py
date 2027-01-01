from collections.abc import Callable, Sequence
import json
from uuid import uuid4

from sqlalchemy import delete
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from alumnx_agent.persistence.db_models import EMBEDDING_DIMENSIONS, KnowledgeChunk
from alumnx_agent.integrations.gemini_client import MAX_EMBEDDING_BATCH_SIZE
from alumnx_agent.knowledge.ingestion import IngestedChunk
from alumnx_agent.knowledge.retrieval import TextEmbedder


_MAX_BATCH_COUNT = min(50, MAX_EMBEDDING_BATCH_SIZE)
_MAX_BATCH_CONTENT_BYTES = 160 * 1024


class KnowledgeBaseIndexer:
    def __init__(
        self,
        *,
        session_factory: Callable[[], AsyncSession],
        embedding_client: TextEmbedder,
    ) -> None:
        self._session_factory = session_factory
        self._embedding_client = embedding_client

    async def index(self, chunks: Sequence[IngestedChunk]) -> int:
        document_id, document_version = self._validate_chunks(chunks)
        texts = [self._embedding_text(chunk) for chunk in chunks]

        embedded_chunks: list[tuple[IngestedChunk, list[float]]] = []
        for batch_start in range(0, len(chunks), _MAX_BATCH_COUNT):
            batch_chunks = chunks[batch_start : batch_start + _MAX_BATCH_COUNT]
            batch_texts = texts[batch_start : batch_start + _MAX_BATCH_COUNT]
            for input_batch, text_batch in _bounded_batches(
                batch_chunks,
                batch_texts,
            ):
                embeddings = await self._embedding_client.embed_texts(text_batch)
                if len(embeddings) != len(input_batch):
                    raise RuntimeError(
                        "Embedding service returned a different number of "
                        "vectors than requested."
                    )
                for chunk, embedding in zip(input_batch, embeddings):
                    if len(embedding) != EMBEDDING_DIMENSIONS:
                        raise RuntimeError(
                            "Knowledge Base embeddings must contain exactly "
                            f"{EMBEDDING_DIMENSIONS} dimensions."
                        )
                    embedded_chunks.append((chunk, embedding))

        source_ids = [chunk.source_id for chunk in chunks]
        rows = [
            {
                "id": uuid4(),
                "document_id": chunk.document_id,
                "document_version": chunk.document_version,
                "source_id": chunk.source_id,
                "title": chunk.title,
                "section": chunk.section,
                "content": chunk.content,
                "embedding": embedding,
                "metadata": {
                    "section_id": chunk.section_id,
                    "chunk_index": chunk.chunk_index,
                },
            }
            for chunk, embedding in embedded_chunks
        ]
        statement = insert(KnowledgeChunk).values(rows)
        statement = statement.on_conflict_do_update(
            index_elements=[
                KnowledgeChunk.document_id,
                KnowledgeChunk.document_version,
                KnowledgeChunk.source_id,
            ],
            set_={
                "title": statement.excluded.title,
                "section": statement.excluded.section,
                "content": statement.excluded.content,
                "embedding": statement.excluded.embedding,
                "metadata": statement.excluded.metadata,
            },
        )
        remove_stale = delete(KnowledgeChunk).where(
            KnowledgeChunk.document_id == document_id,
            KnowledgeChunk.document_version == document_version,
            KnowledgeChunk.source_id.not_in(source_ids),
        )

        async with self._session_factory() as session:
            await session.execute(remove_stale)
            await session.execute(statement)
            await session.commit()
        return len(chunks)

    @staticmethod
    def _validate_chunks(
        chunks: Sequence[IngestedChunk],
    ) -> tuple[str, str]:
        if not chunks:
            raise ValueError("Indexing requires at least one chunk.")

        document_id = chunks[0].document_id
        document_version = chunks[0].document_version
        source_ids: set[str] = set()
        for chunk in chunks:
            if (
                chunk.document_id != document_id
                or chunk.document_version != document_version
            ):
                raise ValueError(
                    "All chunks in one indexing operation must belong to "
                    "the same document and version."
                )
            if not chunk.source_id.strip() or not chunk.content.strip():
                raise ValueError("Chunk source IDs and content must not be empty.")
            if not chunk.title.strip() or not chunk.section.strip():
                raise ValueError("Chunk titles and sections must not be empty.")
            if chunk.source_id in source_ids:
                raise ValueError("Chunk source IDs must be unique.")
            source_ids.add(chunk.source_id)
        return document_id, document_version

    @staticmethod
    def _embedding_text(chunk: IngestedChunk) -> str:
        return f"{chunk.title}\n{chunk.section}\n{chunk.content}"


def _bounded_batches(
    chunks: Sequence[IngestedChunk],
    texts: Sequence[str],
) -> list[tuple[list[IngestedChunk], list[str]]]:
    batches: list[tuple[list[IngestedChunk], list[str]]] = []
    current_chunks: list[IngestedChunk] = []
    current_texts: list[str] = []
    current_bytes = 0

    for chunk, text in zip(chunks, texts):
        item_bytes = len(
            json.dumps(
                {"parts": [{"text": text}]},
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        if item_bytes > _MAX_BATCH_CONTENT_BYTES:
            raise ValueError("A Knowledge Base chunk is too large to embed.")
        if current_chunks and (
            len(current_chunks) >= _MAX_BATCH_COUNT
            or current_bytes + item_bytes > _MAX_BATCH_CONTENT_BYTES
        ):
            batches.append((current_chunks, current_texts))
            current_chunks, current_texts, current_bytes = [], [], 0
        current_chunks.append(chunk)
        current_texts.append(text)
        current_bytes += item_bytes

    if current_chunks:
        batches.append((current_chunks, current_texts))
    return batches

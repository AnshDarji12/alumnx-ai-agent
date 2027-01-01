import pytest

from alumnx_agent.knowledge.ingestion import (
    ChunkingPolicy,
    DocumentSection,
    chunk_sections,
)


def test_chunk_sections_preserves_section_metadata_and_stable_source_ids() -> None:
    sections = [
        DocumentSection(
            section_id="3.1",
            heading="AI FDE Accelerator",
            content="A six-week live program.",
        ),
        DocumentSection(
            section_id="4.2",
            heading="What is an FDE?",
            content="An FDE builds solutions with customers.",
        ),
    ]

    chunks = chunk_sections(
        sections,
        document_title="Alumnx AI Labs Overview",
        document_id="alumnx-overview",
        document_version="2026-12-30",
    )

    assert [chunk.section for chunk in chunks] == ["AI FDE Accelerator", "What is an FDE?"]
    assert [chunk.title for chunk in chunks] == [
        "Alumnx AI Labs Overview",
        "Alumnx AI Labs Overview",
    ]
    assert [chunk.source_id for chunk in chunks] == [
        "alumnx-overview:2026-12-30:3.1:0001",
        "alumnx-overview:2026-12-30:4.2:0001",
    ]
    assert [chunk.content for chunk in chunks] == [
        "A six-week live program.",
        "An FDE builds solutions with customers.",
    ]


def test_chunk_sections_bounds_long_content_and_overlaps_adjacent_chunks() -> None:
    content = (
        "Alpha sentence with useful facts. "
        "Beta sentence with more useful facts. "
        "Gamma sentence with additional details."
    )
    chunks = chunk_sections(
        [
            DocumentSection(
                section_id="overview",
                heading="Overview",
                content=content,
            )
        ],
        document_title="Alumnx Overview",
        document_id="alumnx-overview",
        document_version="v1",
        policy=ChunkingPolicy(max_chars=48, overlap_chars=10),
    )

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 48 for chunk in chunks)
    assert all(
        chunks[index - 1].content[-8:] in chunks[index].content
        for index in range(1, len(chunks))
    )


def test_chunk_sections_does_not_join_different_sections() -> None:
    chunks = chunk_sections(
        [
            DocumentSection("one", "First", "A" * 70),
            DocumentSection("two", "Second", "B" * 70),
        ],
        document_title="Alumnx Overview",
        document_id="kb",
        document_version="v1",
        policy=ChunkingPolicy(max_chars=40, overlap_chars=5),
    )

    assert all(chunk.section == "First" for chunk in chunks if set(chunk.content) == {"A"})
    assert all(chunk.section == "Second" for chunk in chunks if set(chunk.content) == {"B"})
    assert not any("A" in chunk.content and "B" in chunk.content for chunk in chunks)


def test_chunk_sections_skips_empty_sections_and_rejects_duplicate_section_ids() -> None:
    assert chunk_sections(
        [DocumentSection("empty", "Empty", " \n ")],
        document_title="Alumnx Overview",
        document_id="kb",
        document_version="v1",
    ) == []

    with pytest.raises(ValueError, match="unique within a document"):
        chunk_sections(
            [
                DocumentSection("same", "First", "One."),
                DocumentSection("same", "Second", "Two."),
            ],
            document_title="Alumnx Overview",
            document_id="kb",
            document_version="v1",
        )


@pytest.mark.parametrize(
    ("max_chars", "overlap_chars"),
    [(0, 0), (10, 10), (10, 11)],
)
def test_chunking_policy_rejects_invalid_character_budgets(
    max_chars: int,
    overlap_chars: int,
) -> None:
    with pytest.raises(ValueError):
        ChunkingPolicy(max_chars=max_chars, overlap_chars=overlap_chars)

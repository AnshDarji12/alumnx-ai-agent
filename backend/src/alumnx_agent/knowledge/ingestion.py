from dataclasses import dataclass
from urllib.parse import quote


@dataclass(frozen=True)
class DocumentSection:
    section_id: str
    heading: str
    content: str


@dataclass(frozen=True)
class ChunkingPolicy:
    max_chars: int = 2_400
    overlap_chars: int = 240

    def __post_init__(self) -> None:
        if self.max_chars < 1:
            raise ValueError("Maximum chunk size must be positive.")
        if self.overlap_chars < 0:
            raise ValueError("Chunk overlap cannot be negative.")
        if self.overlap_chars >= self.max_chars:
            raise ValueError("Chunk overlap must be smaller than maximum size.")


@dataclass(frozen=True)
class IngestedChunk:
    document_id: str
    document_version: str
    source_id: str
    section_id: str
    title: str
    section: str
    chunk_index: int
    content: str


def chunk_sections(
    sections: list[DocumentSection],
    *,
    document_title: str,
    document_id: str,
    document_version: str,
    policy: ChunkingPolicy = ChunkingPolicy(),
) -> list[IngestedChunk]:
    if not document_title.strip():
        raise ValueError("Document title must not be empty.")
    if not document_id.strip():
        raise ValueError("Document ID must not be empty.")
    if not document_version.strip():
        raise ValueError("Document version must not be empty.")

    section_ids = [section.section_id.strip() for section in sections]
    if any(not section_id for section_id in section_ids):
        raise ValueError("Section IDs must not be empty.")
    if len(section_ids) != len(set(section_ids)):
        raise ValueError("Section IDs must be unique within a document.")

    chunks: list[IngestedChunk] = []
    for section in sections:
        if not section.heading.strip():
            raise ValueError("Section headings must not be empty.")
        content = _normalize_section_text(section.content)
        if not content:
            continue

        escaped_prefix = ":".join(
            quote(value.strip(), safe="-_.")
            for value in (document_id, document_version, section.section_id)
        )
        for chunk_index, text in enumerate(_split_text(content, policy), start=1):
            chunks.append(
                IngestedChunk(
                    document_id=document_id.strip(),
                    document_version=document_version.strip(),
                    source_id=f"{escaped_prefix}:{chunk_index:04d}",
                    section_id=section.section_id.strip(),
                    title=document_title.strip(),
                    section=section.heading.strip(),
                    chunk_index=chunk_index,
                    content=text,
                )
            )
    return chunks


def _normalize_section_text(content: str) -> str:
    paragraphs = [paragraph.strip() for paragraph in content.split("\n\n")]
    return "\n\n".join(paragraph for paragraph in paragraphs if paragraph)


def _split_text(content: str, policy: ChunkingPolicy) -> list[str]:
    chunks: list[str] = []
    start = 0

    while start < len(content):
        end = min(start + policy.max_chars, len(content))
        if end < len(content):
            end = _preferred_break(content, start, end)

        chunk = content[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(content):
            break

        next_start = max(start + 1, end - policy.overlap_chars)
        while next_start < end and content[next_start].isspace():
            next_start += 1
        start = next_start

    return chunks


def _preferred_break(content: str, start: int, hard_end: int) -> int:
    minimum_break = start + (hard_end - start) // 2
    window = content[start:hard_end]
    for separator in ("\n\n", "\n", ". ", " "):
        position = window.rfind(separator)
        if position >= minimum_break - start:
            return start + position + len(separator)
    return hard_end

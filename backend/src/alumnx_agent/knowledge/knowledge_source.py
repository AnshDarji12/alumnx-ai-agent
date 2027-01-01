from hashlib import sha256
import re
from urllib.parse import urlsplit

import httpx

from alumnx_agent.knowledge.ingestion import DocumentSection


ALUMNX_OVERVIEW_DOCUMENT_ID = "1XV5_rqBboCG7tc4SBrIL7GI1VSVTtpEV2TO4MlVrtyk"
ALUMNX_OVERVIEW_URL = (
    "https://docs.google.com/document/d/"
    f"{ALUMNX_OVERVIEW_DOCUMENT_ID}/edit"
)

_DOCUMENT_ID_PATTERN = re.compile(r"/document/d/([A-Za-z0-9_-]+)(?:/|$)")
_SECTION_HEADINGS = {
    "About Alumnx AI Labs",
    "About Vijender Pochampally",
    "Our programs and curriculum",
    "AI and ML career advice",
    "Projects and success stories",
    "FDE Talent Hunt",
}


def google_document_id(document_url: str) -> str:
    parsed_url = urlsplit(document_url)
    if parsed_url.scheme != "https" or parsed_url.hostname != "docs.google.com":
        raise ValueError("The Knowledge Base source must be a Google Docs URL.")
    match = _DOCUMENT_ID_PATTERN.search(parsed_url.path)
    if match is None:
        raise ValueError("The Google Docs URL does not contain a document ID.")
    return match.group(1)


async def fetch_google_document_text(
    document_url: str = ALUMNX_OVERVIEW_URL,
) -> str:
    document_id = google_document_id(document_url)
    export_url = (
        f"https://docs.google.com/document/d/{document_id}/export?format=txt"
    )
    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=httpx.Timeout(30),
    ) as client:
        response = await client.get(export_url)
        response.raise_for_status()
    if not response.text.strip():
        raise ValueError("The exported Knowledge Base document is empty.")
    return response.text


def parse_overview_sections(document_text: str) -> list[DocumentSection]:
    headings: list[tuple[int, str, str]] = []
    for line_index, line in enumerate(document_text.splitlines()):
        match = re.match(r"^\s*(\d+)\.\s+(.+?)\s*$", line)
        if match is None:
            continue
        heading = match.group(2).strip()
        if heading in _SECTION_HEADINGS:
            headings.append((line_index, match.group(1), heading))

    if {heading for _, _, heading in headings} != _SECTION_HEADINGS:
        raise ValueError(
            "The exported Alumnx Overview is missing one or more expected "
            "top-level sections; review the source document before indexing."
        )

    lines = document_text.splitlines()
    sections = []
    for index, (line_index, section_number, heading) in enumerate(headings):
        next_line = (
            headings[index + 1][0]
            if index + 1 < len(headings)
            else len(lines)
        )
        content = "\n".join(lines[line_index + 1 : next_line]).strip()
        if not content:
            raise ValueError(f"Knowledge Base section {heading!r} is empty.")
        sections.append(
            DocumentSection(
                section_id=f"section-{section_number}",
                heading=heading,
                content=content,
            )
        )
    return sections


def document_version(document_text: str) -> str:
    normalized_text = document_text.replace("\r\n", "\n").replace("\r", "\n")
    return f"sha256-{sha256(normalized_text.encode('utf-8')).hexdigest()}"

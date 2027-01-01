import pytest

from alumnx_agent.knowledge.knowledge_source import (
    ALUMNX_OVERVIEW_DOCUMENT_ID,
    document_version,
    google_document_id,
    parse_overview_sections,
)


OVERVIEW_TEXT = """Alumnx AI Labs Company and Program Overview
1. About Alumnx AI Labs
Company facts.
2. About Vijender Pochampally
Founder facts.
3. Our programs and curriculum
Program facts.
4. AI and ML career advice
Career facts.
5. Projects and success stories
Project facts.
6. FDE Talent Hunt
Talent hunt facts.
"""


def test_google_document_id_accepts_only_google_docs_urls() -> None:
    assert google_document_id(
        f"https://docs.google.com/document/d/{ALUMNX_OVERVIEW_DOCUMENT_ID}/edit"
    ) == ALUMNX_OVERVIEW_DOCUMENT_ID

    with pytest.raises(ValueError, match="Google Docs URL"):
        google_document_id("https://example.com/document/d/private/edit")


def test_overview_parser_preserves_all_six_top_level_sections() -> None:
    sections = parse_overview_sections(OVERVIEW_TEXT)

    assert [section.section_id for section in sections] == [
        "section-1",
        "section-2",
        "section-3",
        "section-4",
        "section-5",
        "section-6",
    ]
    assert sections[0].content == "Company facts."
    assert sections[-1].content == "Talent hunt facts."


def test_overview_parser_rejects_an_unrecognized_source_revision() -> None:
    with pytest.raises(ValueError, match="missing one or more"):
        parse_overview_sections("1. About Alumnx AI Labs\nOnly one section.")


def test_document_version_is_stable_across_line_endings() -> None:
    assert document_version("one\r\ntwo") == document_version("one\ntwo")

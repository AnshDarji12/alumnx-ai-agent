from io import BytesIO

from docx import Document
import pytest

from alumnx_agent.agents.resume_processing import (
    MAX_RESUME_BYTES,
    ResumeValidationError,
    extract_profile,
    extract_resume,
)


DOCX_MIME = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)


def _docx_bytes(text: str) -> bytes:
    document = Document()
    document.add_paragraph(text)
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_docx_resume_extracts_minimized_profile_without_contact_details() -> None:
    extracted = extract_resume(
        filename="sample.docx",
        content_type=DOCX_MIME,
        content=_docx_bytes(
            "Alex Candidate alex@example.test\n"
            "Skills: Python, React, SQL\n"
            "2 years of experience\nB.Tech"
        ),
    )

    minimized_profile = extracted.profile.to_minimized_text()
    assert extracted.profile.skills == ("Python", "React", "SQL")
    assert extracted.profile.experience_years == 2
    assert extracted.profile.qualifications == ("B.Tech",)
    assert "alex@example.test" not in minimized_profile
    assert "Alex Candidate" not in minimized_profile


@pytest.mark.parametrize(
    ("filename", "content_type", "content"),
    [
        ("resume.txt", "text/plain", b"Python developer"),
        ("resume.pdf", "application/pdf", b"not a pdf"),
        ("resume.docx", "application/pdf", b"not a document"),
        ("resume.docx", DOCX_MIME, b"not a zip archive"),
    ],
)
def test_resume_parser_rejects_unsupported_or_malformed_files(
    filename: str,
    content_type: str,
    content: bytes,
) -> None:
    with pytest.raises(ResumeValidationError):
        extract_resume(
            filename=filename,
            content_type=content_type,
            content=content,
        )


def test_resume_parser_enforces_upload_size_before_parsing() -> None:
    with pytest.raises(ResumeValidationError, match="5 MB"):
        extract_resume(
            filename="resume.pdf",
            content_type="application/pdf",
            content=b"x" * (MAX_RESUME_BYTES + 1),
        )


def test_profile_extractor_requires_identified_skills_at_workflow_boundary() -> None:
    profile = extract_profile("Alex Candidate has 2 years of experience.")

    assert profile.skills == ()
    assert profile.to_minimized_text() == "Skills: . Experience: 2 years."

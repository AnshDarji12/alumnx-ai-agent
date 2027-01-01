from collections.abc import Iterable
from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePosixPath
import re
from zipfile import BadZipFile, ZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from pypdf import PdfReader
from pypdf.errors import PdfReadError


MAX_RESUME_BYTES = 5 * 1024 * 1024
MAX_RESUME_TEXT_CHARS = 100_000
MAX_PDF_PAGES = 50
MAX_DOCX_ENTRIES = 1_000
MAX_DOCX_UNCOMPRESSED_BYTES = 15 * 1024 * 1024

_PDF_MIME = "application/pdf"
_DOCX_MIME = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)
_SKILL_TERMS = (
    "Python",
    "Java",
    "JavaScript",
    "TypeScript",
    "C++",
    "C#",
    "Go",
    "React",
    "Next.js",
    "Node.js",
    "FastAPI",
    "Django",
    "Flask",
    "SQL",
    "PostgreSQL",
    "MongoDB",
    "MySQL",
    "AWS",
    "Azure",
    "GCP",
    "Docker",
    "Kubernetes",
    "Machine Learning",
    "Deep Learning",
    "NLP",
    "LLMs",
    "RAG",
    "Vector Databases",
    "Data Analysis",
    "Power BI",
    "Tableau",
    "Excel",
    "Figma",
    "HTML",
    "CSS",
    "Git",
    "REST APIs",
    "Linux",
    "Apache Spark",
)
_QUALIFICATION_TERMS = (
    "B.Tech",
    "B.E.",
    "B.Sc",
    "M.Tech",
    "M.E.",
    "M.Sc",
    "MBA",
    "PhD",
    "Diploma",
)


class ResumeValidationError(ValueError):
    """A safe, user-displayable resume validation or extraction failure."""


@dataclass(frozen=True)
class ResumeProfile:
    skills: tuple[str, ...]
    experience_years: float | None
    qualifications: tuple[str, ...]

    def to_minimized_text(self) -> str:
        sections = [f"Skills: {', '.join(self.skills)}"]
        if self.experience_years is not None:
            sections.append(f"Experience: {self.experience_years:g} years")
        if self.qualifications:
            sections.append(f"Qualifications: {', '.join(self.qualifications)}")
        return ". ".join(sections) + "."


@dataclass(frozen=True)
class ExtractedResume:
    text: str
    profile: ResumeProfile


def extract_resume(
    *,
    filename: str,
    content_type: str,
    content: bytes,
) -> ExtractedResume:
    if not content:
        raise ResumeValidationError("The uploaded resume is empty.")
    if len(content) > MAX_RESUME_BYTES:
        raise ResumeValidationError("Resume files must be 5 MB or smaller.")

    suffix = PurePosixPath(filename.replace("\\", "/")).suffix.casefold()
    normalized_type = content_type.partition(";")[0].strip().casefold()
    if suffix == ".pdf" and normalized_type in {"", "application/octet-stream", _PDF_MIME}:
        text = _extract_pdf(content)
    elif suffix == ".docx" and normalized_type in {
        "",
        "application/octet-stream",
        _DOCX_MIME,
    }:
        text = _extract_docx(content)
    else:
        raise ResumeValidationError(
            "Upload a PDF or modern Word (.docx) resume."
        )

    profile = extract_profile(text)
    if not profile.skills:
        raise ResumeValidationError(
            "I couldn't identify supported skills in this resume. "
            "Please try a text-based PDF or DOCX with a skills section."
        )
    return ExtractedResume(text=text, profile=profile)


def extract_profile(text: str) -> ResumeProfile:
    normalized = text.casefold()
    skills = tuple(
        term
        for term in _SKILL_TERMS
        if re.search(
            rf"(?<![\w]){re.escape(term.casefold())}(?![\w])",
            normalized,
        )
    )
    qualifications = tuple(
        term
        for term in _QUALIFICATION_TERMS
        if re.search(
            rf"(?<![\w]){re.escape(term.casefold())}(?![\w])",
            normalized,
        )
    )
    experience_match = re.search(
        r"\b(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)"
        r"(?:\s+of)?\s+(?:professional\s+)?experience\b",
        normalized,
    )
    experience_years = (
        float(experience_match.group(1)) if experience_match else None
    )
    return ResumeProfile(
        skills=skills[:25],
        experience_years=experience_years,
        qualifications=qualifications[:5],
    )


def _extract_pdf(content: bytes) -> str:
    if not content.startswith(b"%PDF-"):
        raise ResumeValidationError("The file is not a valid PDF.")
    try:
        reader = PdfReader(BytesIO(content), strict=False)
        if reader.is_encrypted:
            raise ResumeValidationError("Encrypted PDF resumes are not supported.")
        if not reader.pages or len(reader.pages) > MAX_PDF_PAGES:
            raise ResumeValidationError(
                f"PDF resumes must contain between 1 and {MAX_PDF_PAGES} pages."
            )
        return _bounded_text(page.extract_text() or "" for page in reader.pages)
    except PdfReadError as error:
        raise ResumeValidationError("The PDF resume could not be read.") from error


def _extract_docx(content: bytes) -> str:
    try:
        with ZipFile(BytesIO(content)) as archive:
            entries = archive.infolist()
            if (
                len(entries) > MAX_DOCX_ENTRIES
                or sum(entry.file_size for entry in entries)
                > MAX_DOCX_UNCOMPRESSED_BYTES
                or "word/document.xml" not in archive.namelist()
            ):
                raise ResumeValidationError(
                    "The Word resume is invalid or exceeds document safety limits."
                )
        document = Document(BytesIO(content))
    except (BadZipFile, PackageNotFoundError, ValueError) as error:
        raise ResumeValidationError("The Word resume could not be read.") from error

    parts = [paragraph.text for paragraph in document.paragraphs]
    parts.extend(
        cell.text
        for table in document.tables
        for row in table.rows
        for cell in row.cells
    )
    return _bounded_text(parts)


def _bounded_text(parts: Iterable[str]) -> str:
    remaining = MAX_RESUME_TEXT_CHARS
    selected: list[str] = []
    for part in parts:
        if remaining <= 0:
            break
        text = part.strip()
        if text:
            selected.append(text[:remaining])
            remaining -= len(text)
    text = "\n".join(selected).strip()
    if not text:
        raise ResumeValidationError(
            "No readable text was found. Scanned image-only resumes are not supported."
        )
    return text

import re
from collections.abc import Sequence


_EMAIL = re.compile(
    r"(?<![\w.+-])[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?"
    r"(?:\.[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?)+",
    re.IGNORECASE,
)
_US_SSN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_PHONE_LIKE = re.compile(r"(?<!\w)\+?\d[\d(). \t-]{7,}\d(?!\w)")
_REDACTED_BRACKETS = re.compile(
    r"\[([^\[\]\r\n]*(?:redacted email|redacted phone|redacted identifier)"
    r"[^\[\]\r\n]*)\]",
    re.IGNORECASE,
)
_REDACTED_ANGLES = re.compile(
    r"<([^<>\r\n]*(?:redacted email|redacted phone|redacted identifier)"
    r"[^<>\r\n]*)>",
    re.IGNORECASE,
)
def redact_personal_identifiers(
    text: str,
    *,
    citation_ids: Sequence[str] = (),
) -> str:
    protected_citations: dict[str, str] = {}
    for index, citation_id in enumerate(citation_ids):
        citation = f"[{citation_id}]"
        if citation in text:
            placeholder = f"\x00citation:{index}\x00"
            text = text.replace(citation, placeholder)
            protected_citations[placeholder] = citation

    text = _EMAIL.sub("redacted email", text)
    text = _US_SSN.sub("redacted identifier", text)
    text = _PHONE_LIKE.sub(_redact_phone, text)
    text = _REDACTED_BRACKETS.sub(r"\1", text)
    text = _REDACTED_ANGLES.sub(r"\1", text)
    for placeholder, citation in protected_citations.items():
        text = text.replace(placeholder, citation)
    return text


def _redact_phone(match: re.Match[str]) -> str:
    digits = sum(character.isdigit() for character in match.group())
    if 9 <= digits <= 15:
        return "redacted phone"
    return match.group()

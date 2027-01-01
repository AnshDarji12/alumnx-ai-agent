from alumnx_agent.security.output_safety import redact_personal_identifiers


def test_redacts_common_personal_identifiers_but_preserves_citations() -> None:
    answer = (
        "Email ansh@example.com or call +1 (415) 555-0132. "
        "Reference [kb:415-555-0132] and ID 123-45-6789."
    )

    safe_answer = redact_personal_identifiers(
        answer,
        citation_ids=("kb:415-555-0132",),
    )

    assert safe_answer == (
        "Email redacted email or call redacted phone. "
        "Reference [kb:415-555-0132] and ID redacted identifier."
    )


def test_does_not_redact_short_numbers_or_non_contact_text() -> None:
    text = "The cohort starts in 2027 and lasts 12 weeks."

    assert redact_personal_identifiers(text) == text


def test_redacts_identifiers_inside_non_citation_brackets() -> None:
    text = "[alex@example.test] <alex@example.test>"

    assert redact_personal_identifiers(text) == (
        "redacted email redacted email"
    )

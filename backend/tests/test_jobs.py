import pytest

from alumnx_agent.integrations.jobs import (
    AlumnxJobsMCPClient,
    JobSearchError,
    _parse_job_listings,
    sanitize_search_keyword,
)


def test_job_parser_extracts_only_safe_linked_listings() -> None:
    response = (
        'Here are jobs matching "Python":\n\n'
        "1. **AI Engineer** at Acme\n"
        "   Experience: 2-5 yrs | Location: Bengaluru, India | "
        "Skills: Python, SQL, RAG\n"
        "   Apply: https://alumnx.com/jobs/job-1\n\n"
        "2. **Unsafe result**\n"
        "   Skills: Python\n"
        "   Apply: https://evil.example/jobs/job-2\n"
    )

    jobs = _parse_job_listings(response)

    assert len(jobs) == 1
    assert jobs[0].title == "AI Engineer"
    assert jobs[0].company == "Acme"
    assert jobs[0].experience == "2-5 yrs"
    assert jobs[0].location == "Bengaluru, India"
    assert jobs[0].skills == ("Python", "SQL", "RAG")
    assert jobs[0].url == "https://alumnx.com/jobs/job-1"


def test_job_parser_handles_empty_results_and_rejects_unknown_shapes() -> None:
    assert _parse_job_listings("No matching jobs found.") == []
    with pytest.raises(JobSearchError, match="unsupported response"):
        _parse_job_listings("Unexpected response from the jobs service.")


def test_job_search_keyword_is_bounded_and_removes_contact_data() -> None:
    assert (
        sanitize_search_keyword("AI engineer alex@example.test")
        == "AI engineer"
    )

    with pytest.raises(ValueError):
        sanitize_search_keyword(" ")
    with pytest.raises(ValueError):
        sanitize_search_keyword("x" * 121)


def test_mcp_client_restricts_endpoint_host_to_alumnx_jobs_api() -> None:
    AlumnxJobsMCPClient("https://api.alumnx.com/mcp/private/v1/mcp")

    with pytest.raises(ValueError):
        AlumnxJobsMCPClient("https://evil.example/mcp")
    with pytest.raises(ValueError):
        AlumnxJobsMCPClient("http://api.alumnx.com/mcp")

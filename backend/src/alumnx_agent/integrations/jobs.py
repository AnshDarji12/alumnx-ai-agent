from dataclasses import dataclass
import re
from typing import Literal, Protocol, Sequence
from urllib.parse import urlsplit

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from mcp.shared.exceptions import McpError
from mcp.types import TextContent


_ALLOWED_TOOL_NAMES = frozenset(
    {"search_jobs_by_keyword", "search_jobs_by_resume"}
)
_JOB_HEADER = re.compile(
    r"(?m)^\s*\d+\.\s+\*\*(?P<title>[^*\r\n]{1,200})\*\*"
    r"(?:\s+at\s+(?P<company>[^\r\n]{1,200}))?\s*$"
)
_APPLY_LINK = re.compile(r"(?im)^\s*Apply:\s*(https://\S+)\s*$")


class JobSearchError(RuntimeError):
    """A safe, user-displayable failure from the Alumnx Jobs service."""


@dataclass(frozen=True)
class JobListing:
    title: str
    url: str
    company: str | None = None
    location: str | None = None
    experience: str | None = None
    skills: tuple[str, ...] = ()


class JobSearchClient(Protocol):
    async def search_by_keyword(
        self,
        keyword: str,
        *,
        limit: int = 5,
    ) -> Sequence[JobListing]: ...

    async def search_by_resume_profile(
        self,
        profile_text: str,
        *,
        limit: int = 10,
    ) -> Sequence[JobListing]: ...


def format_keyword_results(
    jobs: Sequence[JobListing],
) -> str:
    if not jobs:
        return "No Alumnx Jobs matched that search."
    lines = ["Alumnx Jobs search results:"]
    for rank, job in enumerate(jobs[:5], start=1):
        title = f"{rank}. {job.title}"
        if job.company:
            title += f" — {job.company}"
        lines.append(title)
        if job.experience:
            lines.append(f"   Experience: {job.experience}")
        if job.location:
            lines.append(f"   Location: {job.location}")
        if job.skills:
            lines.append(f"   Skills: {', '.join(job.skills)}")
        lines.append(f"   Apply: {job.url}")
    return "\n".join(lines)


class AlumnxJobsMCPClient:
    def __init__(self, endpoint: str, *, timeout_seconds: float = 20) -> None:
        parsed = urlsplit(endpoint)
        if (
            parsed.scheme != "https"
            or parsed.hostname != "api.alumnx.com"
            or parsed.username
            or parsed.password
            or parsed.fragment
            or timeout_seconds <= 0
        ):
            raise ValueError("The Alumnx Jobs MCP endpoint is invalid.")
        self._endpoint = endpoint
        self._timeout_seconds = timeout_seconds

    async def search_by_keyword(
        self,
        keyword: str,
        *,
        limit: int = 5,
    ) -> Sequence[JobListing]:
        normalized = sanitize_search_keyword(keyword)
        return await self._call_search(
            "search_jobs_by_keyword",
            {"keyword": normalized, "topN": _bounded_limit(limit, maximum=10)},
        )

    async def search_by_resume_profile(
        self,
        profile_text: str,
        *,
        limit: int = 10,
    ) -> Sequence[JobListing]:
        normalized = profile_text.strip()
        if not normalized or len(normalized) > 2_000:
            raise ValueError("The minimized resume profile is invalid.")
        return await self._call_search(
            "search_jobs_by_resume",
            {"resumeText": normalized, "topN": _bounded_limit(limit, maximum=10)},
        )

    async def _call_search(
        self,
        tool_name: Literal["search_jobs_by_keyword", "search_jobs_by_resume"],
        arguments: dict[str, str | int],
    ) -> Sequence[JobListing]:
        try:
            async with streamablehttp_client(
                self._endpoint,
                timeout=self._timeout_seconds,
                sse_read_timeout=self._timeout_seconds,
            ) as (read_stream, write_stream, _):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    available_tools = await session.list_tools()
                    if tool_name not in {
                        tool.name
                        for tool in available_tools.tools
                        if tool.name in _ALLOWED_TOOL_NAMES
                    }:
                        raise JobSearchError(
                            "The Alumnx Jobs service does not provide the requested search."
                        )
                    result = await session.call_tool(tool_name, arguments)
        except JobSearchError:
            raise
        except (httpx.HTTPError, McpError, OSError, TimeoutError) as error:
            raise JobSearchError(
                "The Alumnx Jobs service could not complete the search."
            ) from error

        if result.isError:
            raise JobSearchError(
                "The Alumnx Jobs service could not complete the search."
            )
        text = "\n".join(
            block.text
            for block in result.content
            if isinstance(block, TextContent)
        )
        if len(text) > 100_000:
            raise JobSearchError("The Alumnx Jobs response was too large.")
        return _parse_job_listings(text)


def sanitize_search_keyword(keyword: str) -> str:
    normalized = re.sub(r"\b(?:my name is|for me|based on my resume)\b", " ", keyword, flags=re.IGNORECASE)
    normalized = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", " ", normalized)
    normalized = re.sub(r"\+?\d[\d\s().-]{6,}\d", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if not normalized or len(normalized) > 120:
        raise ValueError("The job-search keyword is invalid.")
    return normalized


def _bounded_limit(limit: int, *, maximum: int) -> int:
    if not 1 <= limit <= maximum:
        raise ValueError(f"Job search result limit must be between 1 and {maximum}.")
    return limit


def _parse_job_listings(response_text: str) -> list[JobListing]:
    headers = list(_JOB_HEADER.finditer(response_text))
    if not headers:
        if re.search(
            r"\b(no (?:matching )?jobs?|no matches|no results)\b",
            response_text,
            re.I,
        ):
            return []
        if not response_text.strip():
            return []
        raise JobSearchError(
            "The Alumnx Jobs service returned an unsupported response."
        )

    jobs: list[JobListing] = []
    for index, header in enumerate(headers[:10]):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(response_text)
        section = response_text[header.end() : end]
        apply_match = _APPLY_LINK.search(section)
        if apply_match is None:
            continue
        url = apply_match.group(1).rstrip(".,)")
        parsed_url = urlsplit(url)
        if (
            parsed_url.scheme != "https"
            or parsed_url.hostname is None
            or not (
                parsed_url.hostname == "alumnx.com"
                or parsed_url.hostname.endswith(".alumnx.com")
            )
            or parsed_url.username
            or parsed_url.password
        ):
            continue
        jobs.append(
            JobListing(
                title=header.group("title").strip(),
                company=(header.group("company") or "").strip() or None,
                location=_field_value(section, "Location"),
                experience=_field_value(section, "Experience"),
                skills=tuple(
                    skill.strip()
                    for skill in (_field_value(section, "Skills") or "").split(",")
                    if skill.strip()
                ),
                url=url,
            )
        )
    return jobs


def _field_value(section: str, field: str) -> str | None:
    match = re.search(
        rf"(?:^|\|\s*)\s*{re.escape(field)}:\s*(.*?)"
        r"(?=\s+\|\s+[A-Za-z][A-Za-z ]*:\s*|[\r\n]|$)",
        section,
        re.IGNORECASE | re.MULTILINE,
    )
    if match is None:
        return None
    value = match.group(1).strip()
    return value or None

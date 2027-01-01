from dataclasses import dataclass
import re
from time import perf_counter
from collections.abc import Sequence
from uuid import UUID

from alumnx_agent.agents.context_engineering import (
    AnalyticsRecorder,
    ConversationMemory,
    ConversationTurn,
)
from alumnx_agent.integrations.jobs import JobListing, JobSearchClient, JobSearchError
from alumnx_agent.observability.telemetry import AgentEvent, emit_agent_event
from alumnx_agent.security.output_safety import redact_personal_identifiers
from alumnx_agent.agents.sentiment import SentimentEvaluator
from alumnx_agent.agents.resume_processing import (
    ExtractedResume,
    ResumeValidationError,
    extract_resume,
)


@dataclass(frozen=True)
class RankedJob:
    job: JobListing
    score: int
    matching_skills: tuple[str, ...]


class ResumeJobWorkflow:
    def __init__(
        self,
        jobs_client: JobSearchClient,
        *,
        memory: ConversationMemory | None = None,
        analytics_recorder: AnalyticsRecorder | None = None,
        sentiment_evaluator: SentimentEvaluator | None = None,
    ) -> None:
        if analytics_recorder is not None and memory is None:
            raise ValueError(
                "Analytics recording requires persistent conversation memory."
            )
        self._jobs_client = jobs_client
        self._memory = memory
        self._analytics_recorder = analytics_recorder
        self._sentiment_evaluator = sentiment_evaluator

    async def recommend(
        self,
        *,
        filename: str,
        content_type: str,
        content: bytes,
        conversation_id: str,
        owner_id: str,
    ) -> str:
        started = perf_counter()
        try:
            extracted = extract_resume(
                filename=filename,
                content_type=content_type,
                content=content,
            )
        except ResumeValidationError:
            emit_agent_event(
                AgentEvent(
                    stage="resume_processing",
                    outcome="failure",
                    route="resume",
                    category="resume",
                    duration_ms=round((perf_counter() - started) * 1000, 2),
                    error_code="invalid_resume",
                )
            )
            raise
        emit_agent_event(
            AgentEvent(
                stage="resume_processing",
                outcome="success",
                route="resume",
                category="resume",
                duration_ms=round((perf_counter() - started) * 1000, 2),
            )
        )

        search_started = perf_counter()
        try:
            jobs = await self._jobs_client.search_by_resume_profile(
                extracted.profile.to_minimized_text(),
                limit=10,
            )
        except JobSearchError:
            emit_agent_event(
                AgentEvent(
                    stage="mcp_job_search",
                    outcome="failure",
                    route="resume",
                    category="resume",
                    duration_ms=round((perf_counter() - search_started) * 1000, 2),
                    error_code="mcp_search_failed",
                )
            )
            raise
        emit_agent_event(
            AgentEvent(
                stage="mcp_job_search",
                outcome="success",
                route="resume",
                category="resume",
                duration_ms=round((perf_counter() - search_started) * 1000, 2),
            )
        )
        answer = redact_personal_identifiers(
            format_resume_recommendations(
                extracted,
                rank_jobs(extracted, jobs),
            )
        )
        if self._memory is not None:
            await self._memory.append(
                conversation_id,
                owner_id,
                [
                    ConversationTurn(
                        role="user",
                        content=(
                            "Uploaded a resume for job matching; "
                            "the original file was not stored."
                        ),
                    ),
                    ConversationTurn(role="assistant", content=answer),
                ],
            )
        if self._analytics_recorder is not None:
            await self._analytics_recorder.record_interaction_event(
                conversation_id,
                owner_id,
                "resume",
                "resume",
            )
            if self._sentiment_evaluator is not None:
                evaluation = await self._sentiment_evaluator.evaluate(
                    "The user uploaded a resume to request relevant job recommendations.",
                    conversation_id=UUID(conversation_id),
                )
                if evaluation is not None:
                    await self._analytics_recorder.append_usage_event(
                        conversation_id,
                        owner_id,
                        evaluation.usage,
                    )
                    await self._analytics_recorder.append_ai_sentiment_event(
                        conversation_id,
                        owner_id,
                        evaluation.rating,
                    )
        return answer


def rank_jobs(
    extracted: ExtractedResume,
    jobs: Sequence[JobListing],
) -> list[RankedJob]:
    ranked: list[tuple[int, int, RankedJob]] = []
    profile_skills = {
        skill.casefold(): skill for skill in extracted.profile.skills
    }
    for original_order, job in enumerate(jobs):
        job_skills = {skill.casefold() for skill in job.skills}
        searchable_text = " ".join(
            part
            for part in (job.title, job.company or "")
            if part
        ).casefold()
        matching = tuple(
            skill
            for folded, skill in profile_skills.items()
            if folded in job_skills or re.search(
                rf"(?<![\w]){re.escape(folded)}(?![\w])",
                searchable_text,
            )
        )
        score = round(100 * len(matching) / max(len(profile_skills), 1))
        ranked.append(
            (
                -score,
                original_order,
                RankedJob(job=job, score=score, matching_skills=matching),
            )
        )
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in ranked]


def format_resume_recommendations(
    extracted: ExtractedResume,
    ranked_jobs: list[RankedJob],
) -> str:
    profile = extracted.profile
    details = [f"Detected skills: {', '.join(profile.skills)}."]
    if profile.experience_years is not None:
        details.append(f"Experience detected: {profile.experience_years:g} years.")
    if profile.qualifications:
        details.append(
            f"Qualifications detected: {', '.join(profile.qualifications)}."
        )
    details.append("The original resume was processed in memory and was not saved.")

    if not ranked_jobs:
        details.append("No matching Alumnx Jobs were found.")
        return "\n".join(details)

    details.append("Top Alumnx Jobs matches, ranked by listed skill overlap:")
    for rank, match in enumerate(ranked_jobs[:5], start=1):
        job = match.job
        description = f"{rank}. {job.title}"
        if job.company:
            description += f" — {job.company}"
        details.append(description)
        details.append(f"   Listed-skill overlap: {match.score}%")
        if match.matching_skills:
            details.append(
                f"   Matching skills: {', '.join(match.matching_skills)}"
            )
        if job.experience:
            details.append(f"   Experience: {job.experience}")
        if job.location:
            details.append(f"   Location: {job.location}")
        details.append(f"   Apply: {job.url}")
    return "\n".join(details)

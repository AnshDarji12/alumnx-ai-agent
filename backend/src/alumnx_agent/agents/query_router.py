from dataclasses import dataclass
import re
from typing import Literal


FeedbackRating = Literal["Happy", "Neutral", "Not happy"]

QueryRoute = Literal[
    "greeting",
    "knowledge_base",
    "resume",
    "job_search",
    "feedback",
]

_GREETINGS = frozenset(
    {
        "hi",
        "hi there",
        "hello",
        "hello there",
        "hey",
        "hey there",
        "good morning",
        "good afternoon",
        "good evening",
    }
)
_ELONGATED_GREETING = re.compile(
    r"(?:h+i+|h+e+y+|h+e+l{2,}o+)(?:\s+there)?"
)
_GREETING_PREFIX = re.compile(
    r"^\s*(?:h+i+|h+e+y+|h+e+l{2,}o+|good\s+(?:morning|afternoon|evening))"
    r"(?:\s+there)?(?:[\s,!.?:]+|$)",
    re.IGNORECASE,
)
_ACKNOWLEDGEMENTS = frozenset({"thanks", "thank you", "ok", "okay"})
_FAREWELLS = frozenset({"bye", "goodbye"})
_FEEDBACK_RATINGS: dict[str, FeedbackRating] = {
    "happy": "Happy",
    "satisfied": "Happy",
    "i am happy": "Happy",
    "neutral": "Neutral",
    "i am neutral": "Neutral",
    "not happy": "Not happy",
    "not satisfied": "Not happy",
    "i am not happy": "Not happy",
}
_JOB_ACTION = re.compile(
    r"\b(find|search|recommend(?:ation)?s?|match|show|look for)\b",
    re.IGNORECASE,
)
_JOB_TERM = re.compile(
    r"\b(jobs?|openings|opportunities|roles|positions)\b", re.IGNORECASE
)
_JOB_ACTION_PREFIX = re.compile(
    r"^\s*(?:(?:please|can you|could you)\s+)?"
    r"(?:find|search(?: for)?|recommend(?:ation)?s?|match|show|look for)"
    r"(?:\s+me)?\s*",
    re.IGNORECASE,
)
_RESUME_TERM = re.compile(r"\b(resume|cv)\b", re.IGNORECASE)
_RESUME_ACTION = re.compile(
    r"\b(analy[sz]e|review|summari[sz]e|extract|upload|uploaded|attach|attached|send|share)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class QueryDecision:
    route: QueryRoute
    category: str


class QueryRouter:
    """Conservative deterministic routing; uncertain requests use KB retrieval."""

    def route(self, message: str) -> QueryDecision:
        normalized = message.strip().casefold().rstrip(" \t\r\n.,!?")

        if (
            QueryRouter._is_greeting(normalized)
            or normalized in _ACKNOWLEDGEMENTS | _FAREWELLS
        ):
            return QueryDecision(route="greeting", category="greeting")

        if self.feedback_rating(message) is not None:
            return QueryDecision(route="feedback", category="feedback")

        asks_for_jobs = bool(_JOB_ACTION.search(message) and _JOB_TERM.search(message))
        mentions_resume = bool(_RESUME_TERM.search(message))
        asks_to_process_resume = bool(
            mentions_resume and _RESUME_ACTION.search(message)
        )
        knowledge_category = self._knowledge_category(message)
        has_mixed_knowledge_intent = knowledge_category in {
            "cohorts",
            "programs",
            "success_stories",
            "founders",
        }
        if (asks_for_jobs or asks_to_process_resume) and has_mixed_knowledge_intent:
            return QueryDecision(
                route="knowledge_base",
                category=knowledge_category,
            )

        if asks_for_jobs:
            return QueryDecision(
                route="job_search",
                category="resume" if mentions_resume else "jobs",
            )

        if asks_to_process_resume:
            return QueryDecision(route="resume", category="resume")

        return QueryDecision(
            route="knowledge_base",
            category=knowledge_category,
        )

    @staticmethod
    def feedback_rating(message: str) -> FeedbackRating | None:
        normalized = message.strip().casefold()
        if normalized.startswith("feedback:"):
            normalized = normalized[len("feedback:") :].strip()
        normalized = normalized.rstrip(" \t\r\n.,!?")
        return _FEEDBACK_RATINGS.get(normalized)

    @staticmethod
    def greeting_response(message: str) -> str:
        normalized = message.strip().casefold().rstrip(" \t\r\n.,!?")
        if QueryRouter._is_greeting(normalized):
            return "Hi! How can I help with Alumnx today?"
        if normalized in _ACKNOWLEDGEMENTS:
            return "You're welcome! I can help with Alumnx questions."
        return "Goodbye! Feel free to return with Alumnx questions."

    @staticmethod
    def _is_greeting(normalized: str) -> bool:
        return (
            normalized in _GREETINGS
            or _ELONGATED_GREETING.fullmatch(normalized) is not None
        )

    @staticmethod
    def strip_greeting_prefix(message: str) -> str:
        match = _GREETING_PREFIX.match(message)
        if match is None:
            return message.strip()
        question = message[match.end() :].strip()
        return question or message.strip()

    @staticmethod
    def job_keyword(message: str) -> str | None:
        normalized = message.strip().rstrip(" \t\r\n.,!?")
        normalized = _JOB_ACTION_PREFIX.sub("", normalized)
        job_match = _JOB_TERM.search(normalized)
        if job_match is not None:
            before_job = normalized[: job_match.start()].strip()
            after_job = normalized[job_match.end() :].strip()
            location_match = re.search(
                r"\bin\s+([A-Za-z][A-Za-z .,-]{1,60})",
                after_job,
                re.IGNORECASE,
            )
            normalized = before_job or after_job
            if before_job and location_match:
                normalized = f"{before_job} in {location_match.group(1)}"
        normalized = re.sub(
            r"\b(?:based on|matching|matched to|using)\s+(?:my\s+)?(?:resume|cv)\b",
            " ",
            normalized,
            flags=re.IGNORECASE,
        )
        normalized = re.sub(
            r"\b(?:please|me|for|my resume|my cv|the best|suitable)\b",
            " ",
            normalized,
            flags=re.IGNORECASE,
        )
        normalized = re.sub(r"\s+", " ", normalized).strip(" ,.-")
        return normalized or None

    @staticmethod
    def _knowledge_category(message: str) -> str:
        categories = (
            ("success_stories", r"\b(success|outcomes?|placements?|stories)\b"),
            ("cohorts", r"\bcohorts?\b"),
            ("programs", r"\b(programs?|courses?|bootcamps?)\b"),
            ("founders", r"\bfounders?\b"),
            ("jobs", r"\b(jobs?|careers?|roles|positions|openings)\b"),
        )
        for category, pattern in categories:
            if re.search(pattern, message, re.IGNORECASE):
                return category
        return "general"

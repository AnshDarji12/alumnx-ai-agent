import asyncio
from io import BytesIO
import logging

from docx import Document
import pytest

from alumnx_agent.api import ChatUsage
from alumnx_agent.agents.context_engineering import ConversationTurn
from alumnx_agent.integrations.gemini_client import ModelResult, ModelUsage
from alumnx_agent.integrations.jobs import JobListing
from alumnx_agent.agents.resume_workflow import ResumeJobWorkflow
from alumnx_agent.agents.sentiment import SentimentEvaluator


DOCX_MIME = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)


def _docx_bytes() -> bytes:
    document = Document()
    document.add_paragraph(
        "Alex Candidate alex@example.test\n"
        "Skills: Python, React, SQL\n"
        "2 years of experience\nB.Tech"
    )
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


class FakeJobsClient:
    def __init__(self) -> None:
        self.profile_text: str | None = None

    async def search_by_keyword(self, keyword: str, *, limit: int = 5):
        raise AssertionError("Keyword search was not expected.")

    async def search_by_resume_profile(
        self,
        profile_text: str,
        *,
        limit: int = 10,
    ):
        self.profile_text = profile_text
        assert limit == 10
        return [
            JobListing(
                title="Frontend Engineer",
                company="Acme",
                skills=("React", "TypeScript"),
                location="Bengaluru",
                url="https://alumnx.com/jobs/123",
            ),
            JobListing(
                title="Data Engineer",
                company="Example",
                skills=("SQL",),
                url="https://alumnx.com/jobs/456",
            ),
        ]


class FakeMemory:
    def __init__(self) -> None:
        self.saved: list[ConversationTurn] = []

    async def load(self, conversation_id: str, owner_id: str):
        return []

    async def append(
        self,
        conversation_id: str,
        owner_id: str,
        turns: list[ConversationTurn],
    ) -> None:
        assert conversation_id
        assert owner_id == "user-1"
        self.saved.extend(turns)


class FakeSentimentModel:
    def __init__(self) -> None:
        self.user_content = ""

    async def generate(
        self,
        *,
        system_instruction: str,
        user_content: str,
        stage: str,
        max_output_tokens: int = 4096,
    ) -> ModelResult:
        self.user_content = user_content
        assert stage == "sentiment_evaluation"
        assert max_output_tokens == 8
        return ModelResult(
            text="Neutral",
            usage=ModelUsage(
                model="gemini-3.5-flash-lite",
                stage=stage,
                input_tokens=14,
                output_tokens=1,
                estimated_cost_usd=0.000002,
            ),
        )


class FakeAnalyticsRecorder:
    def __init__(self) -> None:
        self.interactions: list[tuple[str, str, str, str]] = []
        self.sentiments: list[tuple[str, str, str]] = []
        self.usage: list[tuple[str, str, ChatUsage]] = []

    async def record_interaction_event(
        self,
        conversation_id: str,
        owner_id: str,
        route: str,
        category: str,
    ) -> None:
        self.interactions.append((conversation_id, owner_id, route, category))

    async def append_ai_sentiment_event(
        self,
        conversation_id: str,
        owner_id: str,
        rating: str,
    ) -> None:
        self.sentiments.append((conversation_id, owner_id, rating))

    async def append_usage_event(
        self,
        conversation_id: str,
        owner_id: str,
        usage: ChatUsage,
    ) -> None:
        self.usage.append((conversation_id, owner_id, usage))


def test_resume_workflow_sends_only_minimized_profile_and_saves_no_raw_resume(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="alumnx_agent.events")
    client = FakeJobsClient()
    memory = FakeMemory()
    workflow = ResumeJobWorkflow(client, memory=memory)

    answer = asyncio.run(
        workflow.recommend(
            filename="resume.docx",
            content_type=DOCX_MIME,
            content=_docx_bytes(),
            conversation_id="conversation-1",
            owner_id="user-1",
        )
    )

    assert client.profile_text is not None
    assert "Python, React, SQL" in client.profile_text
    assert "alex@example.test" not in client.profile_text
    assert "Alex Candidate" not in client.profile_text
    assert answer.index("Frontend Engineer") < answer.index("Data Engineer")
    assert "Listed-skill overlap: 33%" in answer
    assert "alex@example.test" not in answer
    assert memory.saved[0].content == (
        "Uploaded a resume for job matching; the original file was not stored."
    )
    assert memory.saved[1].content == answer
    assert all(
        "alex@example.test" not in record.message
        and "Alex Candidate" not in record.message
        for record in caplog.records
    )


def test_resume_recommendations_redact_identifiers_in_job_results() -> None:
    class PiiJobResults(FakeJobsClient):
        async def search_by_resume_profile(
            self,
            profile_text: str,
            *,
            limit: int = 10,
        ):
            self.profile_text = profile_text
            return [
                JobListing(
                    title="Contact alex@example.test",
                    company="Acme",
                    skills=("React",),
                    url="https://alumnx.com/jobs/123",
                )
            ]

    memory = FakeMemory()
    answer = asyncio.run(
        ResumeJobWorkflow(PiiJobResults(), memory=memory).recommend(
            filename="resume.docx",
            content_type=DOCX_MIME,
            content=_docx_bytes(),
            conversation_id="conversation-pii",
            owner_id="user-1",
        )
    )

    assert "alex@example.test" not in answer
    assert "redacted email" in answer
    assert memory.saved[-1].content == answer


def test_resume_analytics_evaluates_only_synthetic_context_not_resume_content() -> None:
    model = FakeSentimentModel()
    analytics = FakeAnalyticsRecorder()
    workflow = ResumeJobWorkflow(
        FakeJobsClient(),
        memory=FakeMemory(),
        analytics_recorder=analytics,
        sentiment_evaluator=SentimentEvaluator(model),
    )
    conversation_id = "00000000-0000-0000-0000-000000000001"

    asyncio.run(
        workflow.recommend(
            filename="resume.docx",
            content_type=DOCX_MIME,
            content=_docx_bytes(),
            conversation_id=conversation_id,
            owner_id="user-1",
        )
    )

    assert analytics.interactions == [
        (conversation_id, "user-1", "resume", "resume")
    ]
    assert analytics.sentiments == [
        (conversation_id, "user-1", "Neutral")
    ]
    assert analytics.usage[0][2].stage == "sentiment_evaluation"
    assert "Alex Candidate" not in model.user_content
    assert "alex@example.test" not in model.user_content
    assert "Python, React, SQL" not in model.user_content

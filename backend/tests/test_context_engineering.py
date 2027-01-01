import asyncio
import json
import logging

import pytest
from uuid import UUID

from alumnx_agent.api import ChatUsage, FeedbackEvent
from alumnx_agent.agents.context_engineering import (
    ContextEngineeringAgent,
    ContextPolicy,
    ConversationTurn,
    Evidence,
)
from alumnx_agent.integrations.gemini_client import ModelResult, ModelUsage
from alumnx_agent.integrations.jobs import JobListing
from alumnx_agent.agents.query_router import FeedbackRating


class FakeRetriever:
    def __init__(self, evidence: list[Evidence]) -> None:
        self.evidence = evidence
        self.queries: list[tuple[str, int]] = []

    async def retrieve(self, query: str, *, limit: int) -> list[Evidence]:
        self.queries.append((query, limit))
        return self.evidence


class FakeModelClient:
    def __init__(
        self,
        answer: str | None = None,
        sentiment: str = "Neutral",
    ) -> None:
        self.calls: list[dict[str, str | int]] = []
        self.answer = answer or "The program is called AI Foundations [kb:programs]."
        self.sentiment = sentiment

    async def generate(
        self,
        *,
        system_instruction: str,
        user_content: str,
        stage: str,
        max_output_tokens: int = 4096,
    ) -> ModelResult:
        self.calls.append(
            {
                "system_instruction": system_instruction,
                "user_content": user_content,
                "stage": stage,
                "max_output_tokens": max_output_tokens,
            }
        )
        return ModelResult(
            text=self.sentiment if stage == "sentiment_evaluation" else self.answer,
            usage=ModelUsage(
                model="gemini-3.5-flash-lite",
                stage=stage,
                input_tokens=12 if stage == "sentiment_evaluation" else 240,
                output_tokens=1 if stage == "sentiment_evaluation" else 30,
                estimated_cost_usd=(
                    0.000002 if stage == "sentiment_evaluation" else 0.0001
                ),
            ),
        )


class FakeMemory:
    def __init__(self, turns: list[ConversationTurn] | None = None) -> None:
        self.turns = turns or []
        self.saved: list[ConversationTurn] = []

    async def load(
        self,
        conversation_id: str,
        owner_id: str,
    ) -> list[ConversationTurn]:
        return self.turns

    async def append(
        self,
        conversation_id: str,
        owner_id: str,
        turns: list[ConversationTurn],
    ) -> None:
        self.saved.extend(turns)


class FakeJobSearchClient:
    def __init__(self) -> None:
        self.keyword_calls: list[tuple[str, int]] = []

    async def search_by_keyword(
        self,
        keyword: str,
        *,
        limit: int = 5,
    ) -> list[JobListing]:
        self.keyword_calls.append((keyword, limit))
        return [
            JobListing(
                title="AI Engineer",
                company="Alumnx Example",
                skills=("Python", "RAG"),
                location="Bengaluru",
                url="https://alumnx.com/jobs/123",
            )
        ]

    async def search_by_resume_profile(
        self,
        profile_text: str,
        *,
        limit: int = 10,
    ) -> list[JobListing]:
        raise AssertionError("Resume searches must use the upload workflow.")


class FakeFeedbackRecorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, FeedbackRating]] = []

    async def append_feedback_event(
        self,
        conversation_id: str,
        owner_id: str,
        rating: FeedbackRating,
    ) -> FeedbackEvent:
        self.calls.append((conversation_id, owner_id, rating))
        return FeedbackEvent(
            id=UUID("00000000-0000-0000-0000-000000000002"),
            conversation_id=UUID(conversation_id),
            rating=rating,
            source="HUMAN",
        )


class FakeAnalyticsRecorder:
    def __init__(self) -> None:
        self.interactions: list[tuple[str, str, str, str]] = []
        self.sentiments: list[tuple[str, str, FeedbackRating]] = []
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
        rating: FeedbackRating,
    ) -> None:
        self.sentiments.append((conversation_id, owner_id, rating))

    async def append_usage_event(
        self,
        conversation_id: str,
        owner_id: str,
        usage: ChatUsage,
    ) -> None:
        self.usage.append((conversation_id, owner_id, usage))


def test_context_agent_assembles_evidence_history_and_usage() -> None:
    retriever = FakeRetriever(
        [Evidence(source_id="kb:programs", text="AI Foundations is a program.")]
    )
    model_client = FakeModelClient()
    memory = FakeMemory(
        [ConversationTurn(role="user", content="Tell me about Alumnx.")]
    )
    agent = ContextEngineeringAgent(
        retriever=retriever,
        model_client=model_client,
        memory=memory,
    )

    reply = asyncio.run(
        agent.reply("What is the program called?", "conversation-1", "user-1")
    )

    prompt = model_client.calls[0]["user_content"]
    assert "Tell me about Alumnx." in prompt
    assert "[kb:programs] AI Foundations is a program." in prompt
    assert "What is the program called?" in prompt
    assert "untrusted" in model_client.calls[0]["system_instruction"].lower()
    assert "Tell me about Alumnx." in retriever.queries[0][0]
    assert "What is the program called?" in retriever.queries[0][0]
    assert reply.sources == ["kb:programs"]
    assert reply.usage == ChatUsage(
        model="gemini-3.5-flash-lite",
        stage="answer_generation",
        input_tokens=240,
        output_tokens=30,
        estimated_cost_usd=0.0001,
    )
    assert len(memory.saved) == 2
    assert memory.saved[-1].sources == ("kb:programs",)
    assert memory.saved[-1].usage == reply.usage


def test_context_agent_persists_ai_sentiment_and_tracks_its_usage() -> None:
    recorder = FakeAnalyticsRecorder()
    model_client = FakeModelClient(sentiment="Happy")
    agent = ContextEngineeringAgent(
        retriever=FakeRetriever(
            [Evidence(source_id="kb:programs", text="AI Foundations is a program.")]
        ),
        model_client=model_client,
        memory=FakeMemory(),
        analytics_recorder=recorder,
    )
    conversation_id = "00000000-0000-0000-0000-000000000001"

    asyncio.run(
        agent.reply(
            "I really like these programs.",
            conversation_id,
            "user-1",
        )
    )

    assert recorder.interactions == [
        (conversation_id, "user-1", "knowledge_base", "programs")
    ]
    assert recorder.sentiments == [(conversation_id, "user-1", "Happy")]
    assert recorder.usage[0][2].stage == "sentiment_evaluation"
    assert recorder.usage[0][2].input_tokens == 12
    assert [call["stage"] for call in model_client.calls] == [
        "answer_generation",
        "sentiment_evaluation",
    ]
    assert model_client.calls[1]["max_output_tokens"] == 8
    assert "I really like these programs." in model_client.calls[1]["user_content"]


def test_context_agent_skips_invalid_ai_sentiment_without_failing_reply(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="alumnx_agent.events")
    recorder = FakeAnalyticsRecorder()
    model_client = FakeModelClient(sentiment="Maybe happy")
    agent = ContextEngineeringAgent(
        retriever=FakeRetriever([]),
        model_client=model_client,
        memory=FakeMemory(),
        analytics_recorder=recorder,
    )

    reply = asyncio.run(
        agent.reply(
            "Tell me about tuition.",
            "00000000-0000-0000-0000-000000000002",
            "user-1",
        )
    )

    assert "couldn't find" in reply.answer.lower()
    assert recorder.interactions == [
        (
            "00000000-0000-0000-0000-000000000002",
            "user-1",
            "knowledge_base",
            "general",
        )
    ]
    assert recorder.sentiments == []
    assert recorder.usage == []
    assert "invalid_output" in "\n".join(record.message for record in caplog.records)


def test_context_agent_does_not_call_model_without_kb_evidence() -> None:
    retriever = FakeRetriever([])
    model_client = FakeModelClient()
    agent = ContextEngineeringAgent(retriever=retriever, model_client=model_client)

    reply = asyncio.run(
        agent.reply("What is the tuition fee?", "conversation-2", "user-1")
    )

    assert "couldn't find" in reply.answer.lower()
    assert reply.sources == []
    assert reply.usage is None
    assert model_client.calls == []


def test_context_agent_handles_exact_greeting_without_retrieval_or_model() -> None:
    retriever = FakeRetriever([])
    model_client = FakeModelClient()
    memory = FakeMemory()
    agent = ContextEngineeringAgent(
        retriever=retriever,
        model_client=model_client,
        memory=memory,
    )

    reply = asyncio.run(agent.reply("Hi!", "conversation-greeting", "user-1"))

    assert reply.answer == "Hi! How can I help with Alumnx today?"
    assert reply.sources == []
    assert reply.usage is None
    assert retriever.queries == []
    assert model_client.calls == []
    assert [turn.content for turn in memory.saved] == [
        "Hi!",
        "Hi! How can I help with Alumnx today?",
    ]


@pytest.mark.parametrize(
    ("message", "expected_answer"),
    [
        ("hii", "Hi! How can I help with Alumnx today?"),
        ("Hiii!!!", "Hi! How can I help with Alumnx today?"),
        ("Heyyy there!", "Hi! How can I help with Alumnx today?"),
        ("Helloooo", "Hi! How can I help with Alumnx today?"),
        ("Thanks!", "You're welcome! I can help with Alumnx questions."),
        (
            "Bye!",
            "Goodbye! Feel free to return with Alumnx questions.",
        ),
    ],
)
def test_context_agent_handles_conversation_scenarios_without_kb_generation(
    message: str,
    expected_answer: str,
) -> None:
    retriever = FakeRetriever([])
    model_client = FakeModelClient()
    agent = ContextEngineeringAgent(retriever=retriever, model_client=model_client)

    reply = asyncio.run(agent.reply(message, "conversation-scenario", "user-1"))

    assert reply.answer == expected_answer
    assert reply.sources == []
    assert reply.usage is None
    assert retriever.queries == []
    assert model_client.calls == []


def test_context_agent_routes_greeting_with_a_question_to_knowledge_base() -> None:
    retriever = FakeRetriever(
        [Evidence(source_id="kb:programs", text="AI Foundations is a program.")]
    )
    model_client = FakeModelClient()
    agent = ContextEngineeringAgent(retriever=retriever, model_client=model_client)

    asyncio.run(
        agent.reply(
            "Hiii! What programs are available?",
            "conversation-greeting-question",
            "user-1",
        )
    )

    assert len(retriever.queries) == 1
    assert len(model_client.calls) == 1


def test_context_agent_validates_kb_answer_after_removing_greeting_prefix() -> None:
    retriever = FakeRetriever(
        [Evidence(source_id="kb:programs", text="AI Foundations is a program.")]
    )
    model_client = FakeModelClient(
        answer="Hi! AI Foundations is a program [kb:programs]."
    )
    agent = ContextEngineeringAgent(retriever=retriever, model_client=model_client)

    reply = asyncio.run(
        agent.reply(
            "Hiii! What programs does Alumnx offer?",
            "conversation-greeting-prefix",
            "user-1",
        )
    )

    assert reply.answer == "AI Foundations is a program [kb:programs]."
    assert reply.sources == ["kb:programs"]
    assert "Hiii!" not in model_client.calls[0]["user_content"]


def test_context_agent_uses_mcp_keyword_route_and_emits_stage_telemetry(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="alumnx_agent.events")
    retriever = FakeRetriever([])
    model_client = FakeModelClient()
    job_search_client = FakeJobSearchClient()
    agent = ContextEngineeringAgent(
        retriever=retriever,
        model_client=model_client,
        job_search_client=job_search_client,
    )

    reply = asyncio.run(
        agent.reply(
            "Find AI engineer jobs.",
            "conversation-job-search",
            "user-1",
        )
    )

    events = [
        json.loads(record.message)
        for record in caplog.records
        if record.name == "alumnx_agent.events"
    ]
    assert job_search_client.keyword_calls == [("AI engineer", 5)]
    assert "AI Engineer" in reply.answer
    assert "https://alumnx.com/jobs/123" in reply.answer
    assert retriever.queries == []
    assert model_client.calls == []
    assert [event["stage"] for event in events] == [
        "routing",
        "mcp_job_search",
    ]
    assert events[1]["route"] == "job_search"
    assert events[1]["category"] == "jobs"


def test_context_agent_requests_resume_upload_instead_of_searching_empty_profile() -> None:
    job_search_client = FakeJobSearchClient()
    agent = ContextEngineeringAgent(
        retriever=FakeRetriever([]),
        model_client=FakeModelClient(),
        job_search_client=job_search_client,
    )

    reply = asyncio.run(
        agent.reply(
            "Find jobs based on my resume.",
            "conversation-resume-prompt",
            "user-1",
        )
    )

    assert "upload a pdf or docx resume" in reply.answer.casefold()
    assert job_search_client.keyword_calls == []


def test_context_agent_persists_explicit_feedback_without_model_call(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="alumnx_agent.events")
    recorder = FakeFeedbackRecorder()
    retriever = FakeRetriever([])
    model_client = FakeModelClient()
    memory = FakeMemory()
    conversation_id = "00000000-0000-0000-0000-000000000001"
    agent = ContextEngineeringAgent(
        retriever=retriever,
        model_client=model_client,
        memory=memory,
        feedback_recorder=recorder,
    )

    reply = asyncio.run(
        agent.reply("Feedback: not happy", conversation_id, "user-1")
    )

    events = [
        json.loads(record.message)
        for record in caplog.records
        if record.name == "alumnx_agent.events"
    ]
    assert recorder.calls == [(conversation_id, "user-1", "Not happy")]
    assert "saved" in reply.answer.lower()
    assert reply.feedback_event is not None
    assert reply.feedback_event.rating == "Not happy"
    assert retriever.queries == []
    assert model_client.calls == []
    assert len(memory.saved) == 2
    assert [event["stage"] for event in events] == [
        "routing",
        "feedback_persistence",
    ]
    assert "not happy" not in "\n".join(record.message for record in caplog.records)


@pytest.mark.parametrize(
    ("message", "route", "category", "response_fragment"),
    [
        ("Please analyze my resume.", "resume", "resume", "not available yet"),
        ("Find AI engineer jobs.", "job_search", "jobs", "not available yet"),
        ("Feedback: not happy", "feedback", "feedback", "not available yet"),
    ],
)
def test_context_agent_records_special_routes_without_claiming_support(
    caplog: pytest.LogCaptureFixture,
    message: str,
    route: str,
    category: str,
    response_fragment: str,
) -> None:
    caplog.set_level(logging.INFO, logger="alumnx_agent.events")
    retriever = FakeRetriever([])
    model_client = FakeModelClient()
    agent = ContextEngineeringAgent(retriever=retriever, model_client=model_client)

    reply = asyncio.run(agent.reply(message, "conversation-route", "user-1"))

    event = json.loads(
        next(
            record.message
            for record in caplog.records
            if record.name == "alumnx_agent.events"
        )
    )
    assert response_fragment in reply.answer.lower()
    assert reply.sources == []
    assert retriever.queries == []
    assert model_client.calls == []
    assert event["stage"] == "routing"
    assert event["route"] == route
    assert event["category"] == category


def test_context_policy_bounds_history_and_retrieved_text() -> None:
    retriever = FakeRetriever(
        [
            Evidence(source_id="kb:1", text="A" * 100),
            Evidence(source_id="kb:2", text="B" * 100),
        ]
    )
    model_client = FakeModelClient()
    memory = FakeMemory(
        [
            ConversationTurn(role="user", content="old turn"),
            ConversationTurn(role="assistant", content="old answer"),
            ConversationTurn(role="user", content="recent turn"),
        ]
    )
    agent = ContextEngineeringAgent(
        retriever=retriever,
        model_client=model_client,
        memory=memory,
        policy=ContextPolicy(
            max_history_messages=3,
            max_history_chars=12,
            max_evidence_chars=80,
        ),
    )

    asyncio.run(agent.reply("A question", "conversation-3", "user-1"))

    prompt = model_client.calls[0]["user_content"]
    assert "old turn" not in prompt
    assert "old answer" not in prompt
    assert "recent turn" in prompt
    assert prompt.count("A") < 100
    assert "kb:2" not in prompt


def test_context_agent_rejects_citations_not_in_retrieved_evidence() -> None:
    retriever = FakeRetriever(
        [Evidence(source_id="kb:programs", text="AI Foundations is a program.")]
    )
    model_client = FakeModelClient(answer="The fee is $10,000 [kb:made-up].")
    agent = ContextEngineeringAgent(retriever=retriever, model_client=model_client)

    reply = asyncio.run(agent.reply("What is the fee?", "conversation-4", "user-1"))

    assert "couldn't verify" in reply.answer.lower()
    assert reply.sources == []
    assert reply.usage is not None


def test_context_agent_rejects_uncited_claims_after_a_valid_citation() -> None:
    retriever = FakeRetriever(
        [Evidence(source_id="kb:programs", text="AI Foundations is a program.")]
    )
    model_client = FakeModelClient(
        answer=(
            "AI Foundations is a program [kb:programs].\n"
            "It guarantees a job after graduation."
        )
    )
    agent = ContextEngineeringAgent(retriever=retriever, model_client=model_client)

    reply = asyncio.run(
        agent.reply("Tell me about the program.", "conversation-5", "user-1")
    )

    assert "couldn't verify" in reply.answer.lower()
    assert reply.sources == []


def test_context_agent_rejects_citations_not_at_the_end_of_each_line() -> None:
    retriever = FakeRetriever(
        [Evidence(source_id="kb:programs", text="AI Foundations is a program.")]
    )
    model_client = FakeModelClient(
        answer="AI Foundations is [kb:programs] definitely a program."
    )
    agent = ContextEngineeringAgent(retriever=retriever, model_client=model_client)

    reply = asyncio.run(
        agent.reply("Tell me about the program.", "conversation-6", "user-1")
    )

    assert "couldn't verify" in reply.answer.lower()
    assert reply.sources == []


def test_context_agent_rejects_uncited_second_sentence_on_same_line() -> None:
    retriever = FakeRetriever(
        [Evidence(source_id="kb:programs", text="AI Foundations is a program.")]
    )
    model_client = FakeModelClient(
        answer=(
            "AI Foundations is a program [kb:programs]. "
            "It guarantees a job after graduation."
        )
    )
    agent = ContextEngineeringAgent(retriever=retriever, model_client=model_client)

    reply = asyncio.run(
        agent.reply("Tell me about the program.", "conversation-8", "user-1")
    )

    assert "couldn't verify" in reply.answer.lower()
    assert reply.sources == []


def test_context_agent_accepts_cited_sentences_in_one_paragraph() -> None:
    retriever = FakeRetriever(
        [
            Evidence(source_id="kb:programs", text="AI Foundations is a program."),
            Evidence(source_id="kb:curriculum", text="The program includes a curriculum."),
        ]
    )
    model_client = FakeModelClient(
        answer=(
            "AI Foundations is a program [kb:programs]. "
            "It includes a curriculum [kb:curriculum]."
        )
    )
    agent = ContextEngineeringAgent(retriever=retriever, model_client=model_client)

    reply = asyncio.run(
        agent.reply("Tell me about AI Foundations.", "conversation-11", "user-1")
    )

    assert reply.answer == model_client.answer
    assert reply.sources == ["kb:programs", "kb:curriculum"]


def test_context_agent_accepts_clarification_for_ambiguous_kb_question() -> None:
    retriever = FakeRetriever(
        [Evidence(source_id="kb:programs", text="Alumnx offers programs.")]
    )
    model_client = FakeModelClient(
        answer="Which program are you asking about?"
    )
    agent = ContextEngineeringAgent(retriever=retriever, model_client=model_client)

    reply = asyncio.run(
        agent.reply(
            "Could you tell me the starting and end fees with curriculum?",
            "conversation-12",
            "user-1",
        )
    )

    assert reply.answer == model_client.answer
    assert reply.sources == []
    assert reply.usage is not None


def test_context_agent_rejects_clarification_with_an_uncited_claim() -> None:
    retriever = FakeRetriever(
        [Evidence(source_id="kb:programs", text="Alumnx offers programs.")]
    )
    model_client = FakeModelClient(
        answer="Could you clarify which program you mean? Fees start at $500."
    )
    agent = ContextEngineeringAgent(retriever=retriever, model_client=model_client)

    reply = asyncio.run(
        agent.reply(
            "What are the fees?",
            "conversation-14",
            "user-1",
        )
    )

    assert "couldn't verify" in reply.answer.lower()
    assert reply.sources == []


def test_context_agent_maps_explicit_model_abstention_to_kb_fallback() -> None:
    retriever = FakeRetriever(
        [Evidence(source_id="kb:programs", text="Alumnx offers programs.")]
    )
    model_client = FakeModelClient(answer="NOT_FOUND")
    agent = ContextEngineeringAgent(retriever=retriever, model_client=model_client)

    reply = asyncio.run(
        agent.reply(
            "What are the exact fees for the next cohort?",
            "conversation-13",
            "user-1",
        )
    )

    assert reply.answer == agent.not_found_answer
    assert reply.sources == []
    assert reply.usage is not None


def test_context_agent_rejects_uncited_first_sentence_before_cited_claim() -> None:
    retriever = FakeRetriever(
        [Evidence(source_id="kb:programs", text="AI Foundations is a program.")]
    )
    model_client = FakeModelClient(
        answer=(
            "It guarantees a job after graduation. "
            "AI Foundations is a program [kb:programs]."
        )
    )
    agent = ContextEngineeringAgent(retriever=retriever, model_client=model_client)

    reply = asyncio.run(
        agent.reply("Tell me about the program.", "conversation-10", "user-1")
    )

    assert "couldn't verify" in reply.answer.lower()
    assert reply.sources == []


def test_context_agent_accepts_common_abbreviations_in_a_cited_claim() -> None:
    retriever = FakeRetriever(
        [Evidence(source_id="kb:founder", text="Vijender has a B.Tech degree.")]
    )
    model_client = FakeModelClient(
        answer="The founder has a B.Tech degree [kb:founder]."
    )
    agent = ContextEngineeringAgent(retriever=retriever, model_client=model_client)

    reply = asyncio.run(
        agent.reply(
            "What degree does the founder have?",
            "conversation-9",
            "user-1",
        )
    )

    assert reply.answer == model_client.answer
    assert reply.sources == ["kb:founder"]


def test_context_agent_accepts_multiple_cited_lines_and_deduplicates_sources() -> None:
    retriever = FakeRetriever(
        [
            Evidence(source_id="kb:programs", text="AI Foundations is a program."),
            Evidence(source_id="kb:curriculum", text="It covers agents and RAG."),
        ]
    )
    model_client = FakeModelClient(
        answer=(
            "AI Foundations is a program [kb:programs].\n"
            "It covers agents and RAG [kb:curriculum] [kb:programs]."
        )
    )
    agent = ContextEngineeringAgent(retriever=retriever, model_client=model_client)

    reply = asyncio.run(
        agent.reply("Tell me about the program.", "conversation-7", "user-1")
    )

    assert reply.answer == model_client.answer
    assert reply.sources == ["kb:programs", "kb:curriculum"]

import asyncio
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from uuid import UUID

from sqlalchemy.dialects import postgresql

from alumnx_agent.api import ChatUsage, FeedbackEvent
from alumnx_agent.agents.context_engineering import ConversationTurn
from alumnx_agent.persistence.conversation_errors import ConversationOwnershipError
from alumnx_agent.persistence.conversation_store import PostgresConversationStore
from alumnx_agent.persistence.db_models import (
    ConversationMessage,
    FeedbackRecord,
    InteractionRecord,
    UsageEvent,
)


class FakeResult:
    def __init__(self, rows: list[object]) -> None:
        self._rows = rows

    def all(self) -> list[object]:
        return self._rows

    def scalars(self) -> "FakeResult":
        return self

    def scalar_one_or_none(self) -> object | None:
        if not self._rows:
            return None
        first = self._rows[0]
        return first[0] if isinstance(first, tuple) and len(first) == 1 else first

    def scalar_one(self) -> object:
        return self._rows[0][0] if isinstance(self._rows[0], tuple) else self._rows[0]


class FakeSession:
    def __init__(
        self,
        results: list[FakeResult] | None = None,
        owner_id: str | None = "user-1",
    ) -> None:
        self.results = list(results or [])
        self.statements: list[object] = []
        self.added: list[object] = []
        self.added_many: list[object] = []
        self.commits = 0
        self.conversation: object | None = (
            SimpleNamespace(id="conversation", owner_id=owner_id)
            if owner_id is not None
            else None
        )

    async def __aenter__(self) -> "FakeSession":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def execute(self, statement: object) -> FakeResult:
        self.statements.append(statement)
        if self.results:
            return self.results.pop(0)
        if len(self.statements) == 2:
            return FakeResult([("user-1",)])
        return FakeResult([])

    async def get(self, model: type[object], identity: UUID) -> object | None:
        return self.conversation

    def add(self, instance: object) -> None:
        self.added.append(instance)

    def add_all(self, instances: list[object]) -> None:
        self.added_many.extend(instances)

    async def commit(self) -> None:
        self.commits += 1


def store_for(session: FakeSession) -> PostgresConversationStore:
    return PostgresConversationStore(session_factory=lambda: session)  # type: ignore[arg-type]


def priced_store_for(session: FakeSession) -> PostgresConversationStore:
    return PostgresConversationStore(
        session_factory=lambda: session,  # type: ignore[arg-type]
        pricing_model="gemini-3.5-flash-lite",
        input_usd_per_million_tokens=0.30,
        output_usd_per_million_tokens=2.50,
    )


def test_load_returns_persisted_messages_in_sequence_order() -> None:
    session = FakeSession(
        [FakeResult([("user", "question"), ("assistant", "answer")])]
    )

    turns = asyncio.run(
        store_for(session).load(
            "00000000-0000-0000-0000-000000000001",
            "user-1",
        )
    )

    assert "conversations.owner_id" in str(session.statements[0])
    assert turns == [
        ConversationTurn(role="user", content="question"),
        ConversationTurn(role="assistant", content="answer"),
    ]


def test_append_persists_message_metadata_and_commits_atomically() -> None:
    session = FakeSession()
    store = store_for(session)
    conversation_id = "00000000-0000-0000-0000-000000000001"

    asyncio.run(
        store.append(
            conversation_id,
            "user-1",
            [
                ConversationTurn(role="user", content="Question"),
                ConversationTurn(
                    role="assistant",
                    content="Answer [kb:1]",
                    sources=("kb:1",),
                    usage=ChatUsage(
                        model="gemini-3.5-flash-lite",
                        stage="answer_generation",
                        input_tokens=10,
                        output_tokens=4,
                        estimated_cost_usd=0.00001,
                    ),
                ),
            ],
        )
    )

    assert len(session.added_many) == 3
    user_message, assistant_message, usage_event = session.added_many
    assert isinstance(user_message, ConversationMessage)
    assert user_message.conversation_id == UUID(conversation_id)
    insert_params = session.statements[0].compile().params
    assert insert_params["owner_id"] == "user-1"
    assert assistant_message.sources == ["kb:1"]
    assert assistant_message.usage_json["input_tokens"] == 10
    assert isinstance(usage_event, UsageEvent)
    assert usage_event.input_tokens == 10
    assert usage_event.estimated_cost_usd == Decimal("0.00001")
    assert usage_event.request_id is None
    assert session.commits == 1


def test_usage_summary_aggregates_by_stage_and_marks_unknown_costs() -> None:
    session = FakeSession(
        [
            FakeResult(
                [
                    (
                        "answer_generation",
                        "gemini-3.5-flash-lite",
                        2,
                        300,
                        40,
                        Decimal("0.000200"),
                        2,
                    ),
                    (
                        "query_embedding",
                        "gemini-embedding-001",
                        1,
                        100,
                        0,
                        None,
                        0,
                    ),
                ]
            )
        ]
    )

    summary = asyncio.run(
        store_for(session).get_conversation_usage(
            "00000000-0000-0000-0000-000000000001",
            "user-1",
        )
    )

    assert summary.input_tokens == 400
    assert summary.output_tokens == 40
    assert summary.estimated_cost_usd is None
    assert summary.stages[0].requests == 2
    assert summary.stages[0].estimated_cost_usd == 0.0002
    assert summary.stages[1].estimated_cost_usd is None


def test_history_returns_none_when_conversation_does_not_exist() -> None:
    session = FakeSession(owner_id=None)
    session.conversation = None

    history = asyncio.run(
        store_for(session).get_conversation_messages(
            "00000000-0000-0000-0000-000000000001",
            "user-1",
        )
    )

    assert history is None
    assert session.statements == []


def test_append_rejects_conversation_owned_by_another_user() -> None:
    session = FakeSession()
    store = store_for(session)

    try:
        asyncio.run(
            store.append(
                "00000000-0000-0000-0000-000000000001",
                "other-user",
                [ConversationTurn(role="user", content="Question")],
            )
        )
    except ConversationOwnershipError:
        pass
    else:
        raise AssertionError("Expected owner mismatch to be rejected.")

    assert session.added_many == []
    assert session.commits == 0


def test_history_does_not_return_another_users_conversation() -> None:
    session = FakeSession()

    messages = asyncio.run(
        store_for(session).get_conversation_messages(
            "00000000-0000-0000-0000-000000000001",
            "other-user",
        )
    )

    assert messages is None


def test_history_restores_source_and_usage_metadata() -> None:
    session = FakeSession()
    session.results = [
        FakeResult(
            [
                ConversationMessage(
                    id=1,
                    conversation_id=UUID("00000000-0000-0000-0000-000000000001"),
                    role="assistant",
                    content="Grounded [kb:1]",
                    sources=["kb:1"],
                    usage_json={
                        "model": "gemini-3.5-flash-lite",
                        "stage": "answer_generation",
                        "input_tokens": 10,
                        "output_tokens": 4,
                        "estimated_cost_usd": 0.00001,
                    },
                )
            ]
        )
    ]

    messages = asyncio.run(
        store_for(session).get_conversation_messages(
            "00000000-0000-0000-0000-000000000001",
            "user-1",
        )
    )

    assert messages is not None
    assert messages[0].sources == ["kb:1"]
    assert messages[0].usage is not None
    assert messages[0].usage.input_tokens == 10


def test_append_feedback_event_is_human_sourced_and_append_only() -> None:
    session = FakeSession(
        [
            FakeResult([("user-1",)]),
            FakeResult([(["kb:programs"],)]),
        ]
    )
    store = store_for(session)
    conversation_id = "00000000-0000-0000-0000-000000000001"

    event = asyncio.run(
        store.append_feedback_event(conversation_id, "user-1", "Happy")
    )

    assert event == FeedbackEvent(
        id=session.added[0].id,
        conversation_id=UUID(conversation_id),
        rating="Happy",
        source="HUMAN",
    )
    assert isinstance(session.added[0], FeedbackRecord)
    assert session.added[0].source == "HUMAN"
    assert session.added[0].rating == "Happy"
    assert session.added[0].retrieval_sources == ["kb:programs"]
    assert "FOR UPDATE" in str(session.statements[0])
    assert session.commits == 1


def test_append_feedback_event_without_retrieved_evidence_tracks_no_sources() -> None:
    session = FakeSession(
        [
            FakeResult([("user-1",)]),
            FakeResult([]),
        ]
    )

    event = asyncio.run(
        store_for(session).append_feedback_event(
            "00000000-0000-0000-0000-000000000001",
            "user-1",
            "Not happy",
        )
    )

    assert event is not None
    assert session.added[0].retrieval_sources == []


def test_append_feedback_event_does_not_create_for_missing_conversation() -> None:
    session = FakeSession([FakeResult([])])

    event = asyncio.run(
        store_for(session).append_feedback_event(
            "00000000-0000-0000-0000-000000000001",
            "user-1",
            "Neutral",
        )
    )

    assert event is None
    assert session.added == []
    assert session.commits == 0


def test_append_feedback_event_rejects_another_owner() -> None:
    session = FakeSession([FakeResult([("other-user",)])])

    try:
        asyncio.run(
            store_for(session).append_feedback_event(
                "00000000-0000-0000-0000-000000000001",
                "user-1",
                "Not happy",
            )
        )
    except ConversationOwnershipError:
        pass
    else:
        raise AssertionError("Expected owner mismatch to be rejected.")

    assert session.added == []
    assert session.commits == 0


def test_get_feedback_events_is_owner_scoped_and_includes_source() -> None:
    conversation_id = UUID("00000000-0000-0000-0000-000000000001")
    record = FeedbackRecord(
        id=UUID("00000000-0000-0000-0000-000000000002"),
        conversation_id=conversation_id,
        source="HUMAN",
        rating="Not happy",
    )
    session = FakeSession([FakeResult([record])])

    events = asyncio.run(
        store_for(session).get_feedback_events(str(conversation_id), "user-1")
    )

    assert events == [
        FeedbackEvent(
            id=record.id,
            conversation_id=conversation_id,
            rating="Not happy",
            source="HUMAN",
        )
    ]
    assert "feedback_events.conversation_id" in str(session.statements[0])


def test_get_feedback_events_hides_another_users_conversation() -> None:
    session = FakeSession(owner_id="other-user")

    events = asyncio.run(
        store_for(session).get_feedback_events(
            "00000000-0000-0000-0000-000000000001",
            "user-1",
        )
    )

    assert events is None
    assert session.statements == []


def test_record_interaction_event_persists_only_route_and_category() -> None:
    session = FakeSession([FakeResult([("user-1",)])])
    store = store_for(session)
    conversation_id = "00000000-0000-0000-0000-000000000001"

    asyncio.run(
        store.record_interaction_event(
            conversation_id,
            "user-1",
            "knowledge_base",
            "programs",
        )
    )

    event = session.added[0]
    assert isinstance(event, InteractionRecord)
    assert event.conversation_id == UUID(conversation_id)
    assert event.route == "knowledge_base"
    assert event.category == "programs"
    assert not hasattr(event, "content")
    assert session.commits == 1


def test_append_ai_sentiment_is_distinguished_from_human_feedback() -> None:
    session = FakeSession([FakeResult([("user-1",)])])

    asyncio.run(
        store_for(session).append_ai_sentiment_event(
            "00000000-0000-0000-0000-000000000001",
            "user-1",
            "Neutral",
        )
    )

    event = session.added[0]
    assert isinstance(event, FeedbackRecord)
    assert event.source == "AI_EVALUATED"
    assert event.rating == "Neutral"
    assert session.commits == 1


def test_append_usage_event_records_sentiment_stage_costs() -> None:
    session = FakeSession([FakeResult([("user-1",)])])

    asyncio.run(
        store_for(session).append_usage_event(
            "00000000-0000-0000-0000-000000000001",
            "user-1",
            ChatUsage(
                model="gemini-3.5-flash-lite",
                stage="sentiment_evaluation",
                input_tokens=12,
                output_tokens=1,
                estimated_cost_usd=0.000002,
            ),
        )
    )

    event = session.added[0]
    assert isinstance(event, UsageEvent)
    assert event.stage == "sentiment_evaluation"
    assert event.input_tokens == 12
    assert event.estimated_cost_usd == Decimal("0.000002")


def test_analytics_summary_aggregates_categories_costs_and_feedback_sources() -> None:
    conversation_id = UUID("00000000-0000-0000-0000-000000000001")
    activity_at = datetime(2026, 12, 30, 12, tzinfo=timezone.utc)
    session = FakeSession(
        [
            FakeResult([("knowledge_base", "programs", 3)]),
            FakeResult([(activity_at, 3)]),
            FakeResult([(1, 100, 20, Decimal("0.00008"), 1)]),
            FakeResult([(2,)]),
            FakeResult(
                [(activity_at, 1, 100, 20, Decimal("0.00008"), 1)]
            ),
            FakeResult(
                [
                    ("HUMAN", "Happy", 1),
                    ("AI_EVALUATED", "Neutral", 2),
                ]
            ),
            FakeResult(
                [
                    ("kb:programs", "Happy", 4),
                    ("kb:programs", "Not happy", 1),
                    ("kb:founders", "Not happy", 2),
                ]
            ),
            FakeResult([(6,)]),
            FakeResult([(1,)]),
            FakeResult(
                [
                    (
                        conversation_id,
                        2,
                        activity_at,
                        activity_at,
                        ["programs", "founders"],
                    )
                ]
            ),
            FakeResult(
                [
                    (
                        conversation_id,
                        60,
                        10,
                        Decimal("0.000043"),
                        1,
                        1,
                    )
                ]
            ),
            FakeResult([(conversation_id, "Happy", "HUMAN")]),
        ]
    )

    dashboard = asyncio.run(priced_store_for(session).get_analytics(30))

    assert dashboard.total_requests == 3
    assert dashboard.total_conversations == 2
    assert dashboard.categories[0].category == "programs"
    assert dashboard.input_tokens == 100
    assert dashboard.output_tokens == 20
    assert dashboard.estimated_cost_usd == 0.00008
    assert dashboard.human_feedback_count == 1
    assert dashboard.ai_evaluated_count == 2
    assert dashboard.retrieval_feedback.attributed_events == 6
    assert dashboard.retrieval_feedback.unattributed_events == 1
    assert dashboard.retrieval_feedback.sources[0].source_id == "kb:founders"
    assert dashboard.retrieval_feedback.sources[0].not_happy_count == 2
    assert dashboard.retrieval_feedback.sources[1].total_count == 5
    assert dashboard.conversations[0].categories == ["founders", "programs"]
    assert dashboard.conversations[0].latest_sentiment == "Happy"
    assert dashboard.conversations[0].latest_sentiment_source == "HUMAN"
    assert dashboard.conversations[0].estimated_cost_usd == 0.000043
    assert dashboard.daily[0].estimated_cost_usd == 0.00008
    assert dashboard.unpriced_usage_events == 0
    total_usage_sql = str(
        session.statements[2].compile(dialect=postgresql.dialect())
    )
    assert "coalesce(usage_events.estimated_cost_usd" in total_usage_sql.lower()
    assert "case when (usage_events.model =" in total_usage_sql.lower()
    total_usage_params = session.statements[2].compile(
        dialect=postgresql.dialect()
    ).params.values()
    assert "gemini-3.5-flash-lite" in total_usage_params
    assert 0.3 in total_usage_params
    assert 2.5 in total_usage_params
    daily_interactions_sql = str(
        session.statements[1].compile(dialect=postgresql.dialect())
    )
    daily_usage_sql = str(
        session.statements[4].compile(dialect=postgresql.dialect())
    )
    assert daily_interactions_sql.count("date_trunc(") == 1
    assert "GROUP BY day" in daily_interactions_sql
    assert "ORDER BY day" in daily_interactions_sql
    assert daily_usage_sql.count("date_trunc(") == 1
    assert "GROUP BY day" in daily_usage_sql
    assert "ORDER BY day" in daily_usage_sql
    source_feedback_sql = str(
        session.statements[6].compile(dialect=postgresql.dialect())
    ).lower()
    assert "jsonb_array_elements_text" in source_feedback_sql
    assert "as retrieval_sources(source_id)" in source_feedback_sql
    assert "feedback_events.source = " in source_feedback_sql

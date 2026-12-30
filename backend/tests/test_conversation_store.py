import asyncio
from decimal import Decimal
from types import SimpleNamespace
from uuid import UUID

from alumnx_agent.api import ChatUsage
from alumnx_agent.context_engineering import ConversationTurn
from alumnx_agent.conversation_store import PostgresConversationStore
from alumnx_agent.db_models import ConversationMessage, UsageEvent


class FakeResult:
    def __init__(self, rows: list[object]) -> None:
        self._rows = rows

    def all(self) -> list[object]:
        return self._rows

    def scalars(self) -> "FakeResult":
        return self


class FakeSession:
    def __init__(self, results: list[FakeResult] | None = None) -> None:
        self.results = list(results or [])
        self.statements: list[object] = []
        self.added: list[object] = []
        self.added_many: list[object] = []
        self.commits = 0
        self.conversation: object | None = SimpleNamespace(id="conversation")

    async def __aenter__(self) -> "FakeSession":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def execute(self, statement: object) -> FakeResult:
        self.statements.append(statement)
        if self.results:
            return self.results.pop(0)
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


def test_load_returns_persisted_messages_in_sequence_order() -> None:
    session = FakeSession(
        [FakeResult([("user", "question"), ("assistant", "answer")])]
    )

    turns = asyncio.run(
        store_for(session).load("00000000-0000-0000-0000-000000000001")
    )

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
    assert assistant_message.sources == ["kb:1"]
    assert assistant_message.usage_json["input_tokens"] == 10
    assert isinstance(usage_event, UsageEvent)
    assert usage_event.input_tokens == 10
    assert usage_event.estimated_cost_usd == Decimal("0.00001")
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
            "00000000-0000-0000-0000-000000000001"
        )
    )

    assert summary.input_tokens == 400
    assert summary.output_tokens == 40
    assert summary.estimated_cost_usd is None
    assert summary.stages[0].requests == 2
    assert summary.stages[0].estimated_cost_usd == 0.0002
    assert summary.stages[1].estimated_cost_usd is None


def test_history_returns_none_when_conversation_does_not_exist() -> None:
    session = FakeSession()
    session.conversation = None

    history = asyncio.run(
        store_for(session).get_conversation_messages(
            "00000000-0000-0000-0000-000000000001"
        )
    )

    assert history is None
    assert session.statements == []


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
            "00000000-0000-0000-0000-000000000001"
        )
    )

    assert messages is not None
    assert messages[0].sources == ["kb:1"]
    assert messages[0].usage is not None
    assert messages[0].usage.input_tokens == 10

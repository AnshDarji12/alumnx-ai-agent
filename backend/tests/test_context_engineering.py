import asyncio

from alumnx_agent.api import ChatUsage
from alumnx_agent.context_engineering import (
    ContextEngineeringAgent,
    ContextPolicy,
    ConversationTurn,
    Evidence,
)
from alumnx_agent.gemini_client import ModelResult, ModelUsage


class FakeRetriever:
    def __init__(self, evidence: list[Evidence]) -> None:
        self.evidence = evidence
        self.queries: list[tuple[str, int]] = []

    async def retrieve(self, query: str, *, limit: int) -> list[Evidence]:
        self.queries.append((query, limit))
        return self.evidence


class FakeModelClient:
    def __init__(self, answer: str | None = None) -> None:
        self.calls: list[dict[str, str]] = []
        self.answer = answer or "The program is called AI Foundations [kb:programs]."

    async def generate(
        self,
        *,
        system_instruction: str,
        user_content: str,
        stage: str,
    ) -> ModelResult:
        self.calls.append(
            {
                "system_instruction": system_instruction,
                "user_content": user_content,
                "stage": stage,
            }
        )
        return ModelResult(
            text=self.answer,
            usage=ModelUsage(
                model="gemini-3.5-flash-lite",
                stage=stage,
                input_tokens=240,
                output_tokens=30,
                estimated_cost_usd=0.0001,
            ),
        )


class FakeMemory:
    def __init__(self, turns: list[ConversationTurn] | None = None) -> None:
        self.turns = turns or []
        self.saved: list[ConversationTurn] = []

    async def load(self, conversation_id: str) -> list[ConversationTurn]:
        return self.turns

    async def append(
        self,
        conversation_id: str,
        turns: list[ConversationTurn],
    ) -> None:
        self.saved.extend(turns)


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

    reply = asyncio.run(agent.reply("What is the program called?", "conversation-1"))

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


def test_context_agent_does_not_call_model_without_kb_evidence() -> None:
    retriever = FakeRetriever([])
    model_client = FakeModelClient()
    agent = ContextEngineeringAgent(retriever=retriever, model_client=model_client)

    reply = asyncio.run(agent.reply("What is the tuition fee?", "conversation-2"))

    assert "couldn't find" in reply.answer.lower()
    assert reply.sources == []
    assert reply.usage is None
    assert model_client.calls == []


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

    asyncio.run(agent.reply("A question", "conversation-3"))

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

    reply = asyncio.run(agent.reply("What is the fee?", "conversation-4"))

    assert "couldn't verify" in reply.answer.lower()
    assert reply.sources == []
    assert reply.usage is not None

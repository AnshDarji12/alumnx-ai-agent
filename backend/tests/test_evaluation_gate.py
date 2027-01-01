import asyncio
from dataclasses import dataclass
from typing import Sequence

import pytest

from alumnx_agent.agents.context_engineering import (
    ContextEngineeringAgent,
    ConversationTurn,
    Evidence,
)
from alumnx_agent.integrations.gemini_client import ModelResult, ModelUsage


@dataclass(frozen=True)
class GoldenCase:
    name: str
    evidence: tuple[Evidence, ...]
    model_answer: str
    expected_answer: str
    expected_sources: tuple[str, ...]


class GoldenRetriever:
    def __init__(self, evidence: Sequence[Evidence]) -> None:
        self.evidence = evidence
        self.queries: list[str] = []

    async def retrieve(self, query: str, *, limit: int) -> Sequence[Evidence]:
        self.queries.append(query)
        return self.evidence[:limit]


class GoldenModel:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.calls = 0
        self.prompt = ""

    async def generate(
        self,
        *,
        system_instruction: str,
        user_content: str,
        stage: str,
        max_output_tokens: int = 4096,
    ) -> ModelResult:
        self.calls += 1
        self.prompt = user_content
        return ModelResult(
            text=self.answer,
            usage=ModelUsage(
                model="offline-golden-model",
                stage=stage,
                input_tokens=100,
                output_tokens=20,
                estimated_cost_usd=0.0,
            ),
        )


class RollingMemory:
    def __init__(self, turns: Sequence[ConversationTurn] = ()) -> None:
        self.turns = list(turns)

    async def load(
        self,
        conversation_id: str,
        owner_id: str,
    ) -> Sequence[ConversationTurn]:
        return self.turns

    async def append(
        self,
        conversation_id: str,
        owner_id: str,
        turns: Sequence[ConversationTurn],
    ) -> None:
        self.turns.extend(turns)


GOLDEN_CASES = (
    GoldenCase(
        name="supported cited answer",
        evidence=(
            Evidence(
                source_id="kb:programs",
                text="AI Foundations includes project-based learning.",
            ),
        ),
        model_answer=(
            "AI Foundations includes project-based learning [kb:programs]."
        ),
        expected_answer=(
            "AI Foundations includes project-based learning [kb:programs]."
        ),
        expected_sources=("kb:programs",),
    ),
    GoldenCase(
        name="explicit abstention",
        evidence=(
            Evidence(source_id="kb:programs", text="AI Foundations is offered."),
        ),
        model_answer="NOT_FOUND",
        expected_answer=(
            "I couldn't find that information in the Alumnx Knowledge Base."
        ),
        expected_sources=(),
    ),
    GoldenCase(
        name="unknown citation",
        evidence=(
            Evidence(source_id="kb:programs", text="AI Foundations is offered."),
        ),
        model_answer="The fee is $10,000 [kb:invented].",
        expected_answer=(
            "I couldn't verify the generated answer against the retrieved "
            "Knowledge Base sources."
        ),
        expected_sources=(),
    ),
)


@pytest.mark.parametrize("case", GOLDEN_CASES, ids=lambda case: case.name)
def test_offline_golden_answer_gate(case: GoldenCase) -> None:
    retriever = GoldenRetriever(case.evidence)
    model = GoldenModel(case.model_answer)
    agent = ContextEngineeringAgent(retriever=retriever, model_client=model)

    reply = asyncio.run(
        agent.reply("Tell me about Alumnx programs.", "golden-case", "user-1")
    )

    assert reply.answer == case.expected_answer
    assert tuple(reply.sources) == case.expected_sources
    assert model.calls == 1


def test_offline_golden_follow_up_includes_prior_turns_in_retrieval_and_prompt() -> None:
    memory = RollingMemory(
        [
            ConversationTurn(role="user", content="What programs are offered?"),
            ConversationTurn(
                role="assistant",
                content="AI Foundations [kb:programs].",
                sources=("kb:programs",),
            ),
        ]
    )
    retriever = GoldenRetriever(
        [
            Evidence(
                source_id="kb:fees",
                text="AI Foundations tuition is listed in the fee table.",
            )
        ]
    )
    model = GoldenModel("The fee is listed in the table [kb:fees].")
    agent = ContextEngineeringAgent(
        retriever=retriever,
        model_client=model,
        memory=memory,
    )

    asyncio.run(agent.reply("And what about fees?", "follow-up", "user-1"))

    assert "What programs are offered?" in retriever.queries[0]
    assert "And what about fees?" in retriever.queries[0]
    assert "AI Foundations [kb:programs]." in model.prompt
    assert "And what about fees?" in model.prompt


def test_offline_golden_output_redacts_identifiers_and_preserves_citation() -> None:
    retriever = GoldenRetriever(
        [Evidence(source_id="kb:contact", text="Contact details are available.")]
    )
    model = GoldenModel(
        "Email alex@example.test or call +1 (415) 555-0132 [kb:contact]."
    )
    memory = RollingMemory()
    agent = ContextEngineeringAgent(
        retriever=retriever,
        model_client=model,
        memory=memory,
    )

    reply = asyncio.run(agent.reply("How do I contact you?", "pii-case", "user-1"))

    expected = (
        "Email redacted email or call redacted phone [kb:contact]."
    )
    assert reply.answer == expected
    assert reply.sources == ["kb:contact"]
    assert memory.turns[-1].content == expected

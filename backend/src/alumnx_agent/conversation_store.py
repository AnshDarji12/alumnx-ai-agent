from collections.abc import Callable, Sequence
from decimal import Decimal
from uuid import UUID, uuid4

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from alumnx_agent.api import (
    ChatUsage,
    ConversationMessage as ConversationMessageResponse,
    ConversationUsage,
    ConversationUsageStage,
)
from alumnx_agent.context_engineering import ConversationTurn
from alumnx_agent.db_models import (
    ConversationMessage,
    ConversationRecord,
    UsageEvent,
)


class PostgresConversationStore:
    def __init__(
        self,
        *,
        session_factory: Callable[[], AsyncSession],
    ) -> None:
        self._session_factory = session_factory

    async def load(self, conversation_id: str) -> Sequence[ConversationTurn]:
        parsed_id = UUID(conversation_id)
        statement = (
            select(ConversationMessage.role, ConversationMessage.content)
            .where(ConversationMessage.conversation_id == parsed_id)
            .order_by(ConversationMessage.id)
        )
        async with self._session_factory() as session:
            result = await session.execute(statement)
        return [
            ConversationTurn(role=role, content=content)
            for role, content in result.all()
        ]

    async def append(
        self,
        conversation_id: str,
        turns: Sequence[ConversationTurn],
    ) -> None:
        if not turns:
            return
        parsed_id = UUID(conversation_id)
        async with self._session_factory() as session:
            await self._ensure_conversation(session, parsed_id)
            messages = [
                ConversationMessage(
                    conversation_id=parsed_id,
                    role=turn.role,
                    content=turn.content,
                    sources=list(turn.sources),
                    usage_json=(
                        turn.usage.model_dump(mode="json")
                        if turn.usage is not None
                        else None
                    ),
                )
                for turn in turns
            ]
            usage_events = [
                UsageEvent(
                    id=uuid4(),
                    conversation_id=parsed_id,
                    model=turn.usage.model,
                    stage=turn.usage.stage,
                    input_tokens=turn.usage.input_tokens,
                    output_tokens=turn.usage.output_tokens,
                    estimated_cost_usd=(
                        Decimal(str(turn.usage.estimated_cost_usd))
                        if turn.usage.estimated_cost_usd is not None
                        else None
                    ),
                )
                for turn in turns
                if turn.role == "assistant" and turn.usage is not None
            ]
            session.add_all([*messages, *usage_events])
            await session.commit()

    async def get_conversation_usage(
        self,
        conversation_id: str,
    ) -> ConversationUsage:
        parsed_id = UUID(conversation_id)
        statement = (
            select(
                UsageEvent.stage,
                UsageEvent.model,
                func.count(UsageEvent.id),
                func.coalesce(func.sum(UsageEvent.input_tokens), 0),
                func.coalesce(func.sum(UsageEvent.output_tokens), 0),
                func.sum(UsageEvent.estimated_cost_usd),
                func.count(UsageEvent.estimated_cost_usd),
            )
            .where(UsageEvent.conversation_id == parsed_id)
            .group_by(UsageEvent.stage, UsageEvent.model)
            .order_by(UsageEvent.stage, UsageEvent.model)
        )
        async with self._session_factory() as session:
            result = await session.execute(statement)

        stages: list[ConversationUsageStage] = []
        total_input = 0
        total_output = 0
        total_cost = Decimal("0")
        total_requests = 0
        priced_requests = 0
        for stage, model, requests, inputs, outputs, cost, priced in result.all():
            total_input += inputs
            total_output += outputs
            total_requests += requests
            priced_requests += priced
            if cost is not None:
                total_cost += cost
            stages.append(
                ConversationUsageStage(
                    model=model,
                    stage=stage,
                    requests=requests,
                    input_tokens=inputs,
                    output_tokens=outputs,
                    estimated_cost_usd=(
                        float(cost) if priced == requests and cost is not None else None
                    ),
                )
            )

        return ConversationUsage(
            conversation_id=str(parsed_id),
            input_tokens=total_input,
            output_tokens=total_output,
            estimated_cost_usd=(
                float(total_cost)
                if total_requests == priced_requests
                else None
            ),
            stages=stages,
        )

    async def get_conversation_messages(
        self,
        conversation_id: str,
    ) -> list[ConversationMessageResponse] | None:
        parsed_id = UUID(conversation_id)
        async with self._session_factory() as session:
            conversation = await session.get(ConversationRecord, parsed_id)
            if conversation is None:
                return None
            result = await session.execute(
                select(ConversationMessage)
                .where(ConversationMessage.conversation_id == parsed_id)
                .order_by(ConversationMessage.id)
            )
        return [
            ConversationMessageResponse(
                role=message.role,
                content=message.content,
                sources=message.sources,
                usage=(
                    ChatUsage.model_validate(message.usage_json)
                    if message.usage_json is not None
                    else None
                ),
                created_at=message.created_at,
            )
            for message in result.scalars().all()
        ]

    @staticmethod
    async def _ensure_conversation(session: AsyncSession, conversation_id: UUID) -> None:
        statement = (
            insert(ConversationRecord)
            .values(id=conversation_id)
            .on_conflict_do_update(
                index_elements=[ConversationRecord.id],
                set_={"updated_at": func.now()},
            )
        )
        await session.execute(statement)

from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import case, func, select, true, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.elements import ColumnElement

from alumnx_agent.api import (
    AnalyticsCategory,
    AnalyticsConversation,
    AnalyticsDailySummary,
    AnalyticsDashboard,
    AnalyticsSentiment,
    RetrievalFeedbackSummary,
    RetrievalSourceFeedback,
    ChatUsage,
    ConversationMessage as ConversationMessageResponse,
    ConversationUsage,
    ConversationUsageStage,
    FeedbackEvent as FeedbackEventResponse,
)
from alumnx_agent.agents.context_engineering import ConversationTurn
from alumnx_agent.persistence.conversation_errors import ConversationOwnershipError
from alumnx_agent.persistence.db_models import (
    ConversationMessage,
    ConversationRecord,
    FeedbackRecord,
    InteractionRecord,
    UsageEvent,
)
from alumnx_agent.observability.telemetry import current_request_id
from alumnx_agent.agents.query_router import FeedbackRating


class PostgresConversationStore:
    def __init__(
        self,
        *,
        session_factory: Callable[[], AsyncSession],
        pricing_model: str | None = None,
        input_usd_per_million_tokens: float | None = None,
        output_usd_per_million_tokens: float | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._pricing_model = pricing_model
        self._input_usd_per_million_tokens = input_usd_per_million_tokens
        self._output_usd_per_million_tokens = output_usd_per_million_tokens

    async def load(
        self,
        conversation_id: str,
        owner_id: str,
    ) -> Sequence[ConversationTurn]:
        parsed_id = UUID(conversation_id)
        statement = (
            select(ConversationMessage.role, ConversationMessage.content)
            .join(
                ConversationRecord,
                ConversationRecord.id == ConversationMessage.conversation_id,
            )
            .where(
                ConversationMessage.conversation_id == parsed_id,
                ConversationRecord.owner_id == owner_id,
            )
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
        owner_id: str,
        turns: Sequence[ConversationTurn],
    ) -> None:
        if not turns:
            return
        parsed_id = UUID(conversation_id)
        request_id = current_request_id()
        request_uuid = UUID(request_id) if request_id is not None else None
        async with self._session_factory() as session:
            await self._ensure_conversation(session, parsed_id, owner_id)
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
                    request_id=request_uuid,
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
        owner_id: str,
    ) -> ConversationUsage:
        parsed_id = UUID(conversation_id)
        cost_expression = self._estimated_cost_expression()
        statement = (
            select(
                UsageEvent.stage,
                UsageEvent.model,
                func.count(UsageEvent.id),
                func.coalesce(func.sum(UsageEvent.input_tokens), 0),
                func.coalesce(func.sum(UsageEvent.output_tokens), 0),
                func.sum(cost_expression),
                func.count(cost_expression),
            )
            .join(
                ConversationRecord,
                ConversationRecord.id == UsageEvent.conversation_id,
            )
            .where(
                UsageEvent.conversation_id == parsed_id,
                ConversationRecord.owner_id == owner_id,
            )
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
        owner_id: str,
    ) -> list[ConversationMessageResponse] | None:
        parsed_id = UUID(conversation_id)
        async with self._session_factory() as session:
            conversation = await session.get(ConversationRecord, parsed_id)
            if conversation is None or conversation.owner_id != owner_id:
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

    async def get_conversation_owner(self, conversation_id: str) -> str | None:
        parsed_id = UUID(conversation_id)
        async with self._session_factory() as session:
            result = await session.execute(
                select(ConversationRecord.owner_id).where(
                    ConversationRecord.id == parsed_id
                )
            )
        return result.scalar_one_or_none()

    async def conversation_exists(self, conversation_id: str) -> bool:
        parsed_id = UUID(conversation_id)
        async with self._session_factory() as session:
            return await session.get(ConversationRecord, parsed_id) is not None

    async def append_feedback_event(
        self,
        conversation_id: str,
        owner_id: str,
        rating: FeedbackRating,
    ) -> FeedbackEventResponse | None:
        parsed_id = UUID(conversation_id)
        async with self._session_factory() as session:
            owner_result = await session.execute(
                select(ConversationRecord.owner_id)
                .where(ConversationRecord.id == parsed_id)
                .with_for_update()
            )
            conversation_owner = owner_result.scalar_one_or_none()
            if conversation_owner is None:
                return None
            if conversation_owner != owner_id:
                raise ConversationOwnershipError(
                    "The conversation is not owned by the authenticated user."
                )
            event = FeedbackRecord(
                id=uuid4(),
                conversation_id=parsed_id,
                source="HUMAN",
                rating=rating,
                retrieval_sources=(
                    await session.execute(
                        select(ConversationMessage.sources)
                        .where(
                            ConversationMessage.conversation_id == parsed_id,
                            ConversationMessage.role == "assistant",
                        )
                        .order_by(ConversationMessage.id.desc())
                        .limit(1)
                    )
                ).scalar_one_or_none()
                or [],
            )
            session.add(event)
            await session.commit()
        return FeedbackEventResponse(
            id=event.id,
            conversation_id=event.conversation_id,
            rating=event.rating,
            source=event.source,
            created_at=event.created_at,
        )

    async def get_feedback_events(
        self,
        conversation_id: str,
        owner_id: str,
    ) -> list[FeedbackEventResponse] | None:
        parsed_id = UUID(conversation_id)
        async with self._session_factory() as session:
            conversation = await session.get(ConversationRecord, parsed_id)
            if conversation is None or conversation.owner_id != owner_id:
                return None
            result = await session.execute(
                select(FeedbackRecord)
                .where(FeedbackRecord.conversation_id == parsed_id)
                .order_by(FeedbackRecord.created_at, FeedbackRecord.id)
            )
        return [
            FeedbackEventResponse(
                id=event.id,
                conversation_id=event.conversation_id,
                rating=event.rating,
                source=event.source,
                created_at=event.created_at,
            )
            for event in result.scalars().all()
        ]

    async def record_interaction_event(
        self,
        conversation_id: str,
        owner_id: str,
        route: str,
        category: str,
    ) -> None:
        parsed_id = UUID(conversation_id)
        async with self._session_factory() as session:
            owner_result = await session.execute(
                select(ConversationRecord.owner_id)
                .where(ConversationRecord.id == parsed_id)
                .with_for_update()
            )
            if owner_result.scalar_one_or_none() != owner_id:
                raise ConversationOwnershipError(
                    "The conversation is not owned by the authenticated user."
                )
            session.add(
                InteractionRecord(
                    id=uuid4(),
                    conversation_id=parsed_id,
                    route=route,
                    category=category,
                )
            )
            await session.commit()

    async def append_ai_sentiment_event(
        self,
        conversation_id: str,
        owner_id: str,
        rating: FeedbackRating,
    ) -> None:
        parsed_id = UUID(conversation_id)
        async with self._session_factory() as session:
            owner_result = await session.execute(
                select(ConversationRecord.owner_id)
                .where(ConversationRecord.id == parsed_id)
                .with_for_update()
            )
            if owner_result.scalar_one_or_none() != owner_id:
                raise ConversationOwnershipError(
                    "The conversation is not owned by the authenticated user."
                )
            session.add(
                FeedbackRecord(
                    id=uuid4(),
                    conversation_id=parsed_id,
                    source="AI_EVALUATED",
                    rating=rating,
                )
            )
            await session.commit()

    async def append_usage_event(
        self,
        conversation_id: str,
        owner_id: str,
        usage: ChatUsage,
    ) -> None:
        parsed_id = UUID(conversation_id)
        request_id = current_request_id()
        request_uuid = UUID(request_id) if request_id is not None else None
        async with self._session_factory() as session:
            owner_result = await session.execute(
                select(ConversationRecord.owner_id)
                .where(ConversationRecord.id == parsed_id)
                .with_for_update()
            )
            if owner_result.scalar_one_or_none() != owner_id:
                raise ConversationOwnershipError(
                    "The conversation is not owned by the authenticated user."
                )
            session.add(
                UsageEvent(
                    id=uuid4(),
                    request_id=request_uuid,
                    conversation_id=parsed_id,
                    model=usage.model,
                    stage=usage.stage,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    estimated_cost_usd=(
                        Decimal(str(usage.estimated_cost_usd))
                        if usage.estimated_cost_usd is not None
                        else None
                    ),
                )
            )
            await session.commit()

    async def get_analytics(self, days: int) -> AnalyticsDashboard:
        if not 1 <= days <= 90:
            raise ValueError("Analytics period must be between 1 and 90 days.")
        start = datetime.now(timezone.utc) - timedelta(days=days)
        cost_expression = self._estimated_cost_expression()
        async with self._session_factory() as session:
            category_result = await session.execute(
                select(
                    InteractionRecord.route,
                    InteractionRecord.category,
                    func.count(InteractionRecord.id),
                )
                .where(InteractionRecord.created_at >= start)
                .group_by(InteractionRecord.route, InteractionRecord.category)
                .order_by(func.count(InteractionRecord.id).desc())
            )
            interaction_day = func.date_trunc(
                "day",
                InteractionRecord.created_at,
            ).label("day")
            daily_interaction_result = await session.execute(
                select(
                    interaction_day,
                    func.count(InteractionRecord.id),
                )
                .where(InteractionRecord.created_at >= start)
                .group_by("day")
                .order_by("day")
            )
            usage_result = await session.execute(
                select(
                    func.count(UsageEvent.id),
                    func.coalesce(func.sum(UsageEvent.input_tokens), 0),
                    func.coalesce(func.sum(UsageEvent.output_tokens), 0),
                    func.sum(cost_expression),
                    func.count(cost_expression),
                ).where(UsageEvent.created_at >= start)
            )
            total_conversations_result = await session.execute(
                select(func.count(func.distinct(InteractionRecord.conversation_id)))
                .where(InteractionRecord.created_at >= start)
            )
            usage_day = func.date_trunc("day", UsageEvent.created_at).label("day")
            daily_usage_result = await session.execute(
                select(
                    usage_day,
                    func.count(UsageEvent.id),
                    func.coalesce(func.sum(UsageEvent.input_tokens), 0),
                    func.coalesce(func.sum(UsageEvent.output_tokens), 0),
                    func.sum(cost_expression),
                    func.count(cost_expression),
                )
                .where(UsageEvent.created_at >= start)
                .group_by("day")
                .order_by("day")
            )
            feedback_result = await session.execute(
                select(
                    FeedbackRecord.source,
                    FeedbackRecord.rating,
                    func.count(FeedbackRecord.id),
                )
                .where(FeedbackRecord.created_at >= start)
                .group_by(FeedbackRecord.source, FeedbackRecord.rating)
                .order_by(FeedbackRecord.source, FeedbackRecord.rating)
            )
            retrieval_sources = func.jsonb_array_elements_text(
                FeedbackRecord.retrieval_sources
            ).table_valued("source_id").render_derived(
                name="retrieval_sources"
            )
            retrieval_feedback_result = await session.execute(
                select(
                    retrieval_sources.c.source_id,
                    FeedbackRecord.rating,
                    func.count(FeedbackRecord.id),
                )
                .select_from(FeedbackRecord)
                .join(retrieval_sources, true())
                .where(
                    FeedbackRecord.source == "HUMAN",
                    FeedbackRecord.created_at >= start,
                )
                .group_by(retrieval_sources.c.source_id, FeedbackRecord.rating)
            )
            attributed_feedback_result = await session.execute(
                select(func.count(FeedbackRecord.id)).where(
                    FeedbackRecord.source == "HUMAN",
                    FeedbackRecord.created_at >= start,
                    func.jsonb_array_length(FeedbackRecord.retrieval_sources) > 0,
                )
            )
            unattributed_feedback_result = await session.execute(
                select(func.count(FeedbackRecord.id)).where(
                    FeedbackRecord.source == "HUMAN",
                    FeedbackRecord.created_at >= start,
                    func.jsonb_array_length(FeedbackRecord.retrieval_sources) == 0,
                )
            )
            conversation_result = await session.execute(
                select(
                    InteractionRecord.conversation_id,
                    func.count(InteractionRecord.id),
                    func.min(InteractionRecord.created_at),
                    func.max(InteractionRecord.created_at),
                    func.array_agg(func.distinct(InteractionRecord.category)),
                )
                .where(InteractionRecord.created_at >= start)
                .group_by(InteractionRecord.conversation_id)
                .order_by(func.max(InteractionRecord.created_at).desc())
                .limit(100)
            )

            conversation_rows = conversation_result.all()
            conversation_ids = [row[0] for row in conversation_rows]
            usage_by_conversation: dict[UUID, tuple[int, int, float | None]] = {}
            feedback_by_conversation: dict[
                UUID, tuple[str, str]
            ] = {}
            if conversation_ids:
                per_conversation_usage = await session.execute(
                    select(
                        UsageEvent.conversation_id,
                        func.coalesce(func.sum(UsageEvent.input_tokens), 0),
                        func.coalesce(func.sum(UsageEvent.output_tokens), 0),
                        func.sum(cost_expression),
                        func.count(UsageEvent.id),
                        func.count(cost_expression),
                    )
                    .where(
                        UsageEvent.created_at >= start,
                        UsageEvent.conversation_id.in_(conversation_ids),
                    )
                    .group_by(UsageEvent.conversation_id)
                )
                for conversation_id, inputs, outputs, cost, count, priced in (
                    per_conversation_usage.all()
                ):
                    usage_by_conversation[conversation_id] = (
                        inputs,
                        outputs,
                        float(cost) if priced == count and cost is not None else None,
                    )

                per_conversation_feedback = await session.execute(
                    select(
                        FeedbackRecord.conversation_id,
                        FeedbackRecord.rating,
                        FeedbackRecord.source,
                    )
                    .where(
                        FeedbackRecord.created_at >= start,
                        FeedbackRecord.conversation_id.in_(conversation_ids),
                    )
                    .order_by(
                        FeedbackRecord.conversation_id,
                        FeedbackRecord.created_at.desc(),
                        FeedbackRecord.id.desc(),
                    )
                )
                for conversation_id, rating, source in per_conversation_feedback.all():
                    feedback_by_conversation.setdefault(
                        conversation_id,
                        (rating, source),
                    )

        categories = [
            AnalyticsCategory(route=route, category=category, requests=count)
            for route, category, count in category_result.all()
        ]
        daily_interactions = {
            day.date(): count
            for day, count in daily_interaction_result.all()
        }
        daily_usage: dict[date, tuple[int, int, int, float | None]] = {}
        for day, count, inputs, outputs, cost, priced in daily_usage_result.all():
            daily_usage[day.date()] = (
                inputs,
                outputs,
                count,
                float(cost) if priced == count and cost is not None else None,
            )
        all_days = sorted(set(daily_interactions) | set(daily_usage))
        daily = [
            AnalyticsDailySummary(
                day=day,
                requests=daily_interactions.get(day, 0),
                input_tokens=daily_usage.get(day, (0, 0, 0, None))[0],
                output_tokens=daily_usage.get(day, (0, 0, 0, None))[1],
                estimated_cost_usd=daily_usage.get(day, (0, 0, 0, None))[3],
            )
            for day in all_days
        ]

        usage_count, input_tokens, output_tokens, cost, priced_count = (
            usage_result.all()[0]
        )
        total_conversations = total_conversations_result.scalar_one()
        unpriced_usage_events = usage_count - priced_count
        sentiment_distribution = [
            AnalyticsSentiment(rating=rating, source=source, count=count)
            for source, rating, count in feedback_result.all()
        ]
        human_feedback_count = sum(
            item.count for item in sentiment_distribution if item.source == "HUMAN"
        )
        ai_evaluated_count = sum(
            item.count
            for item in sentiment_distribution
            if item.source == "AI_EVALUATED"
        )
        retrieval_feedback_by_source: dict[str, dict[str, int]] = {}
        for source_id, rating, count in retrieval_feedback_result.all():
            source_counts = retrieval_feedback_by_source.setdefault(
                source_id,
                {"Happy": 0, "Neutral": 0, "Not happy": 0},
            )
            source_counts[rating] = count
        retrieval_sources_summary = [
            RetrievalSourceFeedback(
                source_id=source_id,
                happy_count=counts["Happy"],
                neutral_count=counts["Neutral"],
                not_happy_count=counts["Not happy"],
                total_count=sum(counts.values()),
            )
            for source_id, counts in sorted(
                retrieval_feedback_by_source.items(),
                key=lambda item: (
                    -item[1]["Not happy"],
                    -sum(item[1].values()),
                    item[0],
                ),
            )[:50]
        ]
        retrieval_feedback = RetrievalFeedbackSummary(
            attributed_events=attributed_feedback_result.scalar_one(),
            unattributed_events=unattributed_feedback_result.scalar_one(),
            sources=retrieval_sources_summary,
        )
        total_requests = sum(item.requests for item in categories)
        conversations = [
            AnalyticsConversation(
                conversation_id=str(conversation_id),
                requests=requests,
                first_seen_at=first_seen,
                last_seen_at=last_seen,
                categories=sorted(category_list or []),
                input_tokens=usage_by_conversation.get(
                    conversation_id,
                    (0, 0, None),
                )[0],
                output_tokens=usage_by_conversation.get(
                    conversation_id,
                    (0, 0, None),
                )[1],
                estimated_cost_usd=usage_by_conversation.get(
                    conversation_id,
                    (0, 0, None),
                )[2],
                latest_sentiment=(
                    feedback_by_conversation[conversation_id][0]
                    if conversation_id in feedback_by_conversation
                    else None
                ),
                latest_sentiment_source=(
                    feedback_by_conversation[conversation_id][1]
                    if conversation_id in feedback_by_conversation
                    else None
                ),
            )
            for (
                conversation_id,
                requests,
                first_seen,
                last_seen,
                category_list,
            ) in conversation_rows
        ]
        return AnalyticsDashboard(
            days=days,
            generated_at=datetime.now(timezone.utc),
            total_conversations=total_conversations,
            total_requests=total_requests,
            total_feedback=human_feedback_count + ai_evaluated_count,
            human_feedback_count=human_feedback_count,
            ai_evaluated_count=ai_evaluated_count,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=(
                float(cost)
                if unpriced_usage_events == 0 and cost is not None
                else (0.0 if usage_count == 0 else None)
            ),
            unpriced_usage_events=unpriced_usage_events,
            categories=categories,
            sentiment_distribution=sentiment_distribution,
            retrieval_feedback=retrieval_feedback,
            daily=daily,
            conversations=conversations,
        )

    def _estimated_cost_expression(self) -> ColumnElement[Any]:
        if (
            self._pricing_model is None
            or self._input_usd_per_million_tokens is None
            or self._output_usd_per_million_tokens is None
        ):
            return UsageEvent.estimated_cost_usd

        calculated_cost = (
            UsageEvent.input_tokens * self._input_usd_per_million_tokens
            + UsageEvent.output_tokens * self._output_usd_per_million_tokens
        ) / 1_000_000
        return func.coalesce(
            UsageEvent.estimated_cost_usd,
            case(
                (UsageEvent.model == self._pricing_model, calculated_cost),
                else_=None,
            ),
        )

    @staticmethod
    async def _ensure_conversation(
        session: AsyncSession,
        conversation_id: UUID,
        owner_id: str,
    ) -> None:
        insert_statement = (
            insert(ConversationRecord)
            .values(id=conversation_id, owner_id=owner_id)
            .on_conflict_do_nothing(index_elements=[ConversationRecord.id])
        )
        await session.execute(insert_statement)
        owner_statement = (
            select(ConversationRecord.owner_id)
            .where(ConversationRecord.id == conversation_id)
            .with_for_update()
        )
        result = await session.execute(owner_statement)
        if result.scalar_one_or_none() != owner_id:
            raise ConversationOwnershipError(
                "The conversation is not owned by the authenticated user."
            )
        await session.execute(
            update(ConversationRecord)
            .where(
                ConversationRecord.id == conversation_id,
                ConversationRecord.owner_id == owner_id,
            )
            .values(updated_at=func.now())
        )

from collections.abc import Callable
from datetime import date, datetime, timezone
from decimal import Decimal, ROUND_CEILING
import math
from typing import Any
from uuid import uuid4

from sqlalchemy import case, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.elements import ColumnElement

from alumnx_agent.persistence.budget_types import (
    ModelBudgetReservation,
    MonthlyBudgetExceeded,
)
from alumnx_agent.persistence.db_models import (
    ModelBudgetPeriod,
    ModelBudgetReservationRecord,
    UsageEvent,
)


_COST_QUANTUM = Decimal("0.000000000001")
_MILLION = Decimal("1000000")


class PostgresMonthlyModelBudget:
    def __init__(
        self,
        *,
        session_factory: Callable[[], AsyncSession],
        pricing_model: str,
        input_usd_per_million_tokens: float | None,
        output_usd_per_million_tokens: float | None,
        monthly_budget_usd: float,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not pricing_model.strip():
            raise ValueError("The budget pricing model must not be empty.")
        if (
            input_usd_per_million_tokens is None
            or output_usd_per_million_tokens is None
        ):
            raise ValueError(
                "Both token reference prices are required for a monthly budget."
            )
        for rate in (
            input_usd_per_million_tokens,
            output_usd_per_million_tokens,
            monthly_budget_usd,
        ):
            if not math.isfinite(rate) or rate < 0:
                raise ValueError("Budget prices and limits must be finite and non-negative.")
        self._session_factory = session_factory
        self._pricing_model = pricing_model
        self._input_price = Decimal(str(input_usd_per_million_tokens))
        self._output_price = Decimal(str(output_usd_per_million_tokens))
        self._monthly_budget = Decimal(str(monthly_budget_usd))
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    async def reserve(
        self,
        estimated_cost_usd: Decimal,
    ) -> ModelBudgetReservation:
        amount = _quantize_cost(estimated_cost_usd)
        if amount < 0:
            raise ValueError("A budget reservation cannot be negative.")

        now = self._clock().astimezone(timezone.utc)
        month_start = date(now.year, now.month, 1)
        next_month = (
            date(now.year + 1, 1, 1)
            if now.month == 12
            else date(now.year, now.month + 1, 1)
        )
        month_end = datetime.combine(next_month, datetime.min.time(), timezone.utc)
        retry_after = max(
            1,
            math.ceil((month_end - now).total_seconds()),
        )

        async with self._session_factory() as session:
            historical_cost_result = await session.execute(
                select(
                    func.coalesce(
                        func.sum(self._estimated_cost_expression()),
                        0,
                    )
                ).where(
                    UsageEvent.created_at >= datetime.combine(
                        month_start,
                        datetime.min.time(),
                        timezone.utc,
                    ),
                    UsageEvent.created_at < month_end,
                )
            )
            historical_cost = _quantize_cost(
                Decimal(str(historical_cost_result.scalar_one()))
            )
            if historical_cost + amount > self._monthly_budget:
                raise MonthlyBudgetExceeded(retry_after)

            table = ModelBudgetPeriod.__table__
            insert_statement = insert(ModelBudgetPeriod).values(
                month_start=month_start,
                reserved_usd=historical_cost + amount,
            )
            insert_statement = insert_statement.on_conflict_do_update(
                index_elements=[table.c.month_start],
                set_={
                    "reserved_usd": table.c.reserved_usd + amount,
                    "updated_at": func.now(),
                },
                where=(
                    table.c.reserved_usd + amount <= self._monthly_budget
                ),
            ).returning(table.c.reserved_usd)
            result = await session.execute(insert_statement)
            if result.scalar_one_or_none() is None:
                raise MonthlyBudgetExceeded(retry_after)

            reservation_id = uuid4()
            session.add(
                ModelBudgetReservationRecord(
                    id=reservation_id,
                    month_start=month_start,
                    reserved_usd=amount,
                )
            )
            await session.commit()

        return ModelBudgetReservation(
            id=reservation_id,
            month_start=month_start,
            reserved_usd=amount,
        )

    async def settle(
        self,
        reservation: ModelBudgetReservation,
        actual_estimated_cost_usd: Decimal,
    ) -> None:
        actual = _quantize_cost(actual_estimated_cost_usd)
        if actual < 0:
            raise ValueError("Settled model cost cannot be negative.")

        async with self._session_factory() as session:
            result = await session.execute(
                update(ModelBudgetReservationRecord)
                .where(
                    ModelBudgetReservationRecord.id == reservation.id,
                    ModelBudgetReservationRecord.settled_at.is_(None),
                )
                .values(
                    actual_usd=actual,
                    settled_at=func.now(),
                )
                .returning(
                    ModelBudgetReservationRecord.month_start,
                    ModelBudgetReservationRecord.reserved_usd,
                )
            )
            row = result.one_or_none()
            if row is None:
                raise RuntimeError(
                    "The monthly model-budget reservation is missing or already settled."
                )
            month_start, reserved = row
            await session.execute(
                update(ModelBudgetPeriod)
                .where(ModelBudgetPeriod.month_start == month_start)
                .values(
                    reserved_usd=(
                        ModelBudgetPeriod.reserved_usd
                        + actual
                        - reserved
                    ),
                    updated_at=func.now(),
                )
            )
            await session.commit()

    def _estimated_cost_expression(self) -> ColumnElement[Any]:
        calculated_cost = (
            UsageEvent.input_tokens * self._input_price
            + UsageEvent.output_tokens * self._output_price
        ) / _MILLION
        return func.coalesce(
            UsageEvent.estimated_cost_usd,
            case(
                (UsageEvent.model == self._pricing_model, calculated_cost),
                else_=None,
            ),
        )


def _quantize_cost(value: Decimal) -> Decimal:
    return value.quantize(_COST_QUANTUM, rounding=ROUND_CEILING)

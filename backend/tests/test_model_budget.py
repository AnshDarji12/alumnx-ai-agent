import asyncio
from datetime import date, datetime, timezone
from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy.dialects import postgresql

from alumnx_agent.persistence.budget_types import (
    ModelBudgetReservation,
    MonthlyBudgetExceeded,
)
from alumnx_agent.persistence.db_models import ModelBudgetReservationRecord
from alumnx_agent.persistence.model_budget import PostgresMonthlyModelBudget


class FakeResult:
    def __init__(self, row: object | None) -> None:
        self.row = row

    def scalar_one(self) -> object:
        assert self.row is not None
        return self.row[0] if isinstance(self.row, tuple) else self.row

    def scalar_one_or_none(self) -> object | None:
        if self.row is None:
            return None
        return self.row[0] if isinstance(self.row, tuple) else self.row

    def one_or_none(self) -> object | None:
        return self.row


class FakeSession:
    def __init__(self, results: list[FakeResult]) -> None:
        self.results = list(results)
        self.statements: list[object] = []
        self.added: list[object] = []
        self.commits = 0

    async def __aenter__(self) -> "FakeSession":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def execute(self, statement: object) -> FakeResult:
        self.statements.append(statement)
        return self.results.pop(0)

    def add(self, instance: object) -> None:
        self.added.append(instance)

    async def commit(self) -> None:
        self.commits += 1


def budget_for(session: FakeSession) -> PostgresMonthlyModelBudget:
    return PostgresMonthlyModelBudget(
        session_factory=lambda: session,  # type: ignore[arg-type]
        pricing_model="gemini-3.5-flash-lite",
        input_usd_per_million_tokens=0.30,
        output_usd_per_million_tokens=2.50,
        monthly_budget_usd=0.55,
        clock=lambda: datetime(2027, 1, 15, tzinfo=timezone.utc),
    )


def test_reservation_is_atomic_and_includes_historical_usage() -> None:
    session = FakeSession(
        [
            FakeResult((Decimal("0.10"),)),
            FakeResult((Decimal("0.20"),)),
        ]
    )

    reservation = asyncio.run(budget_for(session).reserve(Decimal("0.10")))

    assert reservation.month_start == date(2027, 1, 1)
    assert reservation.reserved_usd == Decimal("0.100000000000")
    assert isinstance(session.added[0], ModelBudgetReservationRecord)
    assert session.added[0].id == reservation.id
    assert session.commits == 1
    historical_query = str(
        session.statements[0].compile(dialect=postgresql.dialect())
    ).lower()
    reservation_query = str(
        session.statements[1].compile(dialect=postgresql.dialect())
    ).lower()
    assert "usage_events.model" in historical_query
    assert "on conflict (month_start) do update" in reservation_query
    assert "model_budget_periods.reserved_usd +" in reservation_query
    assert Decimal("0.55") in session.statements[1].compile(
        dialect=postgresql.dialect()
    ).params.values()


def test_reservation_rejects_historical_spend_over_limit() -> None:
    session = FakeSession([FakeResult((Decimal("0.54"),))])

    with pytest.raises(MonthlyBudgetExceeded):
        asyncio.run(budget_for(session).reserve(Decimal("0.02")))

    assert len(session.statements) == 1
    assert session.commits == 0


def test_reservation_rejects_concurrent_spend_that_would_cross_limit() -> None:
    session = FakeSession(
        [
            FakeResult((Decimal("0.10"),)),
            FakeResult(None),
        ]
    )

    with pytest.raises(MonthlyBudgetExceeded):
        asyncio.run(budget_for(session).reserve(Decimal("0.10")))

    assert session.commits == 0


def test_settlement_releases_unused_reservation_amount() -> None:
    reservation = ModelBudgetReservation(
        id=uuid4(),
        month_start=date(2027, 1, 1),
        reserved_usd=Decimal("0.10"),
    )
    session = FakeSession(
        [
            FakeResult(
                (date(2027, 1, 1), Decimal("0.10")),
            ),
            FakeResult(None),
        ]
    )

    asyncio.run(
        budget_for(session).settle(reservation, Decimal("0.01"))
    )

    settle_sql = str(
        session.statements[0].compile(dialect=postgresql.dialect())
    ).lower()
    period_sql = str(
        session.statements[1].compile(dialect=postgresql.dialect())
    ).lower()
    assert "settled_at is null" in settle_sql
    assert "model_budget_periods.reserved_usd +" in period_sql
    assert session.commits == 1

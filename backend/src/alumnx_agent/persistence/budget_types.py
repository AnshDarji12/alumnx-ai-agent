from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Protocol
from uuid import UUID


@dataclass(frozen=True)
class ModelBudgetReservation:
    id: UUID
    month_start: date
    reserved_usd: Decimal


class MonthlyModelBudget(Protocol):
    async def reserve(
        self,
        estimated_cost_usd: Decimal,
    ) -> ModelBudgetReservation: ...

    async def settle(
        self,
        reservation: ModelBudgetReservation,
        actual_estimated_cost_usd: Decimal,
    ) -> None: ...


class MonthlyBudgetExceeded(RuntimeError):
    def __init__(self, retry_after_seconds: int) -> None:
        super().__init__("The estimated monthly model-cost budget was reached.")
        self.retry_after_seconds = max(1, retry_after_seconds)

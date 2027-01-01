import asyncio
import logging

import pytest

from alumnx_agent.persistence.budget_types import MonthlyBudgetExceeded
from alumnx_agent.integrations.gemini_client import ModelResult
from alumnx_agent.agents.sentiment import SentimentEvaluator


class BudgetLimitedModel:
    async def generate(
        self,
        *,
        system_instruction: str,
        user_content: str,
        stage: str,
        max_output_tokens: int = 4096,
    ) -> ModelResult:
        raise MonthlyBudgetExceeded(3600)


def test_sentiment_evaluation_skips_when_monthly_budget_is_exhausted(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="alumnx_agent.events")
    evaluation = asyncio.run(
        SentimentEvaluator(BudgetLimitedModel()).evaluate("Synthetic user text")
    )

    assert evaluation is None
    assert "monthly_budget_exceeded" in "\n".join(
        record.message for record in caplog.records
    )

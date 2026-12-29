import asyncio
import json

import httpx
import pytest

from alumnx_agent.gateway import (
    GeminiGateway,
    GeminiGatewayConfig,
    LLMGatewayError,
)


def test_gateway_config_loads_key_model_and_optional_token_prices() -> None:
    config = GeminiGatewayConfig.from_environment(
        {
            "GEMINI_API_KEY": "  private-test-key  ",
            "GEMINI_MODEL": "gemini-2.5-flash",
            "GEMINI_INPUT_USD_PER_MILLION_TOKENS": "0.1",
            "GEMINI_OUTPUT_USD_PER_MILLION_TOKENS": "0.4",
        }
    )

    assert config is not None
    assert config.api_key == "private-test-key"
    assert config.model == "gemini-2.5-flash"
    assert config.input_usd_per_million_tokens == 0.1
    assert config.output_usd_per_million_tokens == 0.4
    assert GeminiGatewayConfig.from_environment({}) is None


def test_gateway_config_rejects_invalid_token_price() -> None:
    with pytest.raises(ValueError, match="GEMINI_INPUT_USD_PER_MILLION_TOKENS"):
        GeminiGatewayConfig.from_environment(
            {
                "GEMINI_API_KEY": "test-key",
                "GEMINI_INPUT_USD_PER_MILLION_TOKENS": "-0.5",
            }
        )


def test_gemini_gateway_sends_context_and_reports_query_usage() -> None:
    seen: dict[str, object] = {}

    async def respond(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["api_key"] = request.headers["x-goog-api-key"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "Grounded answer [kb:1]"}]}}
                ],
                "usageMetadata": {
                    "promptTokenCount": 100,
                    "candidatesTokenCount": 20,
                },
            },
        )

    transport = httpx.MockTransport(respond)
    gateway = GeminiGateway(
        GeminiGatewayConfig(
            api_key="test-key-never-used-outside-this-mock",
            model="gemini-2.5-flash",
            input_usd_per_million_tokens=0.1,
            output_usd_per_million_tokens=0.4,
        ),
        transport=transport,
    )

    result = asyncio.run(
        gateway.generate(
            system_instruction="Answer only from supplied evidence.",
            user_content="Evidence: [kb:1] Programs",
            stage="answer_generation",
        )
    )

    assert result.text == "Grounded answer [kb:1]"
    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 20
    assert result.usage.stage == "answer_generation"
    assert result.usage.estimated_cost_usd == pytest.approx(0.000018)
    assert seen["api_key"] == "test-key-never-used-outside-this-mock"
    request_body = seen["body"]
    assert isinstance(request_body, dict)
    assert "Answer only from supplied evidence." in request_body["systemInstruction"]["parts"][0]["text"]
    assert "Evidence: [kb:1] Programs" in request_body["contents"][0]["parts"][0]["text"]


def test_gemini_gateway_surfaces_provider_errors_without_response_body() -> None:
    async def respond(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="private provider details")

    gateway = GeminiGateway(
        GeminiGatewayConfig(api_key="test-key"),
        transport=httpx.MockTransport(respond),
    )

    with pytest.raises(LLMGatewayError, match="HTTP 429") as error:
        asyncio.run(
            gateway.generate(
                system_instruction="Instructions",
                user_content="Question",
                stage="answer_generation",
            )
        )

    assert "private provider details" not in str(error.value)


def test_gemini_gateway_rejects_missing_usage_metadata() -> None:
    async def respond(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "Answer"}]}}]},
        )

    gateway = GeminiGateway(
        GeminiGatewayConfig(api_key="test-key"),
        transport=httpx.MockTransport(respond),
    )

    with pytest.raises(LLMGatewayError, match="usage metadata"):
        asyncio.run(
            gateway.generate(
                system_instruction="Instructions",
                user_content="Question",
                stage="answer_generation",
            )
        )

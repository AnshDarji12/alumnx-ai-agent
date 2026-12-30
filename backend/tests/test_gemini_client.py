import asyncio
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from google import genai
from google.genai import errors, types

from alumnx_agent import gemini_client
from alumnx_agent.gemini_client import GeminiClient, GeminiClientConfig, GeminiClientError


def test_gemini_client_config_loads_fde_key_proxy_model_and_prices() -> None:
    config = GeminiClientConfig.from_environment(
        {
            "GEMINI_FDE_TALENT_HUNT_KEY": "  private-test-key  ",
            "GEMINI_BASE_URL": "https://proxy.example.test",
            "GEMINI_MODEL": "gemini-3.5-flash-lite",
            "GEMINI_EMBEDDING_MODEL": "gemini-embedding-001",
            "GEMINI_INPUT_USD_PER_MILLION_TOKENS": "0.1",
            "GEMINI_OUTPUT_USD_PER_MILLION_TOKENS": "0.4",
        }
    )

    assert config is not None
    assert config.api_key == "private-test-key"
    assert config.base_url == "https://proxy.example.test"
    assert config.model == "gemini-3.5-flash-lite"
    assert config.embedding_model == "gemini-embedding-001"
    assert config.embedding_dimensions == 768
    assert config.input_usd_per_million_tokens == 0.1
    assert config.output_usd_per_million_tokens == 0.4
    assert GeminiClientConfig.from_environment({}) is None


def test_gemini_client_defaults_to_fde_endpoint_and_recommended_models() -> None:
    config = GeminiClientConfig.from_environment(
        {"GEMINI_FDE_TALENT_HUNT_KEY": "test-key"}
    )

    assert config is not None
    assert config.base_url == "https://fde-talent-hunt-geminikeys.onrender.com"
    assert config.model == "gemini-3.5-flash-lite"
    assert config.embedding_model == "gemini-embedding-001"
    assert config.embedding_dimensions == 768


def test_gemini_client_config_rejects_invalid_token_price() -> None:
    with pytest.raises(ValueError, match="GEMINI_INPUT_USD_PER_MILLION_TOKENS"):
        GeminiClientConfig.from_environment(
            {
                "GEMINI_FDE_TALENT_HUNT_KEY": "test-key",
                "GEMINI_INPUT_USD_PER_MILLION_TOKENS": "-0.5",
            }
        )


def test_gemini_client_config_rejects_non_https_proxy_url() -> None:
    with pytest.raises(ValueError, match="HTTPS"):
        GeminiClientConfig(
            api_key="test-key",
            base_url="http://proxy.example.test",
        )


class FakeModels:
    def __init__(self) -> None:
        self.generate_args: dict[str, Any] | None = None
        self.embedding_args: dict[str, Any] | None = None
        self.generation_result = SimpleNamespace(
            text="Grounded answer [kb:1]",
            usage_metadata=SimpleNamespace(
                prompt_token_count=100,
                candidates_token_count=20,
            ),
        )
        self.embedding_result = SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[0.1, 0.2]),
                SimpleNamespace(values=[0.3, 0.4]),
            ]
        )
        self.generate_error: Exception | None = None

    async def generate_content(self, **kwargs: Any) -> Any:
        self.generate_args = kwargs
        if self.generate_error is not None:
            raise self.generate_error
        return self.generation_result

    async def embed_content(self, **kwargs: Any) -> Any:
        self.embedding_args = kwargs
        return self.embedding_result


class FakeSdkClient:
    def __init__(self) -> None:
        self.models = FakeModels()
        self.aio = SimpleNamespace(models=self.models)


def test_gemini_client_uses_sdk_model_and_reports_usage() -> None:
    sdk_client = FakeSdkClient()
    model_client = GeminiClient(
        GeminiClientConfig(
            api_key="test-key",
            model="gemini-3.5-flash-lite",
            input_usd_per_million_tokens=0.1,
            output_usd_per_million_tokens=0.4,
        ),
        sdk_client=sdk_client,
    )

    result = asyncio.run(
        model_client.generate(
            system_instruction="Answer only from supplied evidence.",
            user_content="Evidence: [kb:1] Programs",
            stage="answer_generation",
        )
    )

    assert result.text == "Grounded answer [kb:1]"
    assert result.usage.model == "gemini-3.5-flash-lite"
    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 20
    assert result.usage.stage == "answer_generation"
    assert result.usage.estimated_cost_usd == pytest.approx(0.000018)
    assert sdk_client.models.generate_args is not None
    assert sdk_client.models.generate_args["model"] == "gemini-3.5-flash-lite"
    assert sdk_client.models.generate_args["contents"] == "Evidence: [kb:1] Programs"
    config = sdk_client.models.generate_args["config"]
    assert config.system_instruction == "Answer only from supplied evidence."
    assert config.max_output_tokens == 4096


def test_gemini_client_rejects_requests_over_provider_size_limit() -> None:
    sdk_client = FakeSdkClient()
    model_client = GeminiClient(
        GeminiClientConfig(api_key="test-key"),
        sdk_client=sdk_client,
    )

    with pytest.raises(GeminiClientError, match="200 KB"):
        asyncio.run(
            model_client.generate(
                system_instruction="Instructions",
                user_content="x" * (201 * 1024),
                stage="answer_generation",
            )
        )

    assert sdk_client.models.generate_args is None


def test_gemini_client_sanitizes_provider_errors() -> None:
    sdk_client = FakeSdkClient()
    sdk_client.models.generate_error = errors.APIError(
        429,
        {"error": {"message": "private provider body"}},
    )
    model_client = GeminiClient(
        GeminiClientConfig(api_key="test-key"),
        sdk_client=sdk_client,
    )

    with pytest.raises(GeminiClientError, match="429") as error:
        asyncio.run(
            model_client.generate(
                system_instruction="Instructions",
                user_content="Question",
                stage="answer_generation",
            )
        )

    assert "monthly budget" in str(error.value)
    assert "private provider body" not in str(error.value)


def test_gemini_client_rejects_missing_usage_metadata() -> None:
    sdk_client = FakeSdkClient()
    sdk_client.models.generation_result.usage_metadata = None
    model_client = GeminiClient(
        GeminiClientConfig(api_key="test-key"),
        sdk_client=sdk_client,
    )

    with pytest.raises(GeminiClientError, match="usage metadata"):
        asyncio.run(
            model_client.generate(
                system_instruction="Instructions",
                user_content="Question",
                stage="answer_generation",
            )
        )


def test_gemini_client_batches_embedding_001_and_validates_result_count() -> None:
    sdk_client = FakeSdkClient()
    model_client = GeminiClient(
        GeminiClientConfig(api_key="test-key", embedding_dimensions=2),
        sdk_client=sdk_client,
    )

    vectors = asyncio.run(model_client.embed_texts(["first chunk", "second chunk"]))

    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    embedding_args = sdk_client.models.embedding_args
    assert embedding_args is not None
    assert embedding_args["model"] == "gemini-embedding-001"
    assert embedding_args["contents"] == ["first chunk", "second chunk"]
    assert embedding_args["config"].output_dimensionality == 2


def test_gemini_client_rejects_embedding_batches_over_provider_limit() -> None:
    sdk_client = FakeSdkClient()
    model_client = GeminiClient(
        GeminiClientConfig(api_key="test-key"),
        sdk_client=sdk_client,
    )

    with pytest.raises(GeminiClientError, match="100 texts"):
        asyncio.run(model_client.embed_texts(["chunk"] * 101))

    assert sdk_client.models.embedding_args is None


def test_gemini_client_rejects_embedding_dimension_mismatch() -> None:
    sdk_client = FakeSdkClient()
    sdk_client.models.embedding_result = SimpleNamespace(
        embeddings=[SimpleNamespace(values=[0.1, 0.2])]
    )
    model_client = GeminiClient(
        GeminiClientConfig(api_key="test-key"),
        sdk_client=sdk_client,
    )

    with pytest.raises(GeminiClientError, match="unexpected dimension"):
        asyncio.run(model_client.embed_texts(["a chunk"]))


def test_gemini_client_uses_custom_base_url_with_google_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def make_client(**kwargs: Any) -> FakeSdkClient:
        captured.update(kwargs)
        return FakeSdkClient()

    monkeypatch.setattr(gemini_client.genai, "Client", make_client)
    config = GeminiClientConfig(api_key="test-key")

    GeminiClient(config)

    assert captured["api_key"] == "test-key"
    assert captured["http_options"].base_url == (
        "https://fde-talent-hunt-geminikeys.onrender.com"
    )
    assert captured["http_options"].retry_options.attempts == 1


def test_gemini_sdk_request_is_sent_to_fde_base_url_without_network() -> None:
    seen: dict[str, str] = {}

    async def respond(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["api_key"] = request.headers["x-goog-api-key"]
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "Grounded [kb:1]"}]}}
                ],
                "usageMetadata": {
                    "promptTokenCount": 100,
                    "candidatesTokenCount": 20,
                },
            },
        )

    async def run_request() -> None:
        async_client = httpx.AsyncClient(
            transport=httpx.MockTransport(respond)
        )
        sdk_client = genai.Client(
            api_key="mock-fde-key",
            http_options=types.HttpOptions(
                base_url="https://fde-talent-hunt-geminikeys.onrender.com",
                httpx_async_client=async_client,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        model_client = GeminiClient(
            GeminiClientConfig(api_key="mock-fde-key"),
            sdk_client=sdk_client,
        )
        result = await model_client.generate(
            system_instruction="Use the supplied evidence.",
            user_content="[kb:1] Sample",
            stage="answer_generation",
        )
        assert result.text == "Grounded [kb:1]"
        await sdk_client.aio.aclose()

    asyncio.run(run_request())

    assert seen["url"].startswith(
        "https://fde-talent-hunt-geminikeys.onrender.com/"
    )
    assert seen["api_key"] == "mock-fde-key"

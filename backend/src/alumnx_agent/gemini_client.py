from dataclasses import dataclass
import json
import math
import os
from typing import Mapping, Protocol, Sequence
from urllib.parse import urlsplit

from google import genai
from google.genai import errors, types
import httpx


FDE_GEMINI_BASE_URL = "https://fde-talent-hunt-geminikeys.onrender.com"
DEFAULT_GENERATION_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_EMBEDDING_DIMENSIONS = 768
MAX_REQUEST_BYTES = 200 * 1024
MAX_EMBEDDING_BATCH_SIZE = 100
MAX_OUTPUT_TOKENS = 4096


@dataclass(frozen=True)
class ModelUsage:
    model: str
    stage: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float | None


@dataclass(frozen=True)
class ModelResult:
    text: str
    usage: ModelUsage


@dataclass(frozen=True)
class GeminiClientConfig:
    api_key: str
    base_url: str = FDE_GEMINI_BASE_URL
    model: str = DEFAULT_GENERATION_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS
    input_usd_per_million_tokens: float | None = None
    output_usd_per_million_tokens: float | None = None
    timeout_seconds: float = 30

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str] | None = None,
    ) -> "GeminiClientConfig | None":
        settings = os.environ if environment is None else environment
        api_key = settings.get("GEMINI_FDE_TALENT_HUNT_KEY", "").strip()
        if not api_key:
            return None

        def read_price(variable: str) -> float | None:
            value = settings.get(variable, "").strip()
            if not value:
                return None
            try:
                price = float(value)
            except ValueError as error:
                raise ValueError(f"{variable} must be a non-negative number.") from error
            if not math.isfinite(price) or price < 0:
                raise ValueError(f"{variable} must be a non-negative number.")
            return price

        return cls(
            api_key=api_key,
            base_url=settings.get("GEMINI_BASE_URL", FDE_GEMINI_BASE_URL).strip(),
            model=settings.get("GEMINI_MODEL", DEFAULT_GENERATION_MODEL).strip(),
            embedding_model=settings.get(
                "GEMINI_EMBEDDING_MODEL",
                DEFAULT_EMBEDDING_MODEL,
            ).strip(),
            embedding_dimensions=int(
                settings.get(
                    "GEMINI_EMBEDDING_DIMENSIONS",
                    str(DEFAULT_EMBEDDING_DIMENSIONS),
                )
            ),
            input_usd_per_million_tokens=read_price(
                "GEMINI_INPUT_USD_PER_MILLION_TOKENS"
            ),
            output_usd_per_million_tokens=read_price(
                "GEMINI_OUTPUT_USD_PER_MILLION_TOKENS"
            ),
        )

    def __post_init__(self) -> None:
        if not self.api_key.strip():
            raise ValueError("A Gemini API key is required.")
        if not self.model.strip():
            raise ValueError("A Gemini model name is required.")
        if not self.embedding_model.strip():
            raise ValueError("A Gemini embedding model name is required.")
        if self.embedding_dimensions < 1:
            raise ValueError("Embedding dimensions must be a positive integer.")
        if self.timeout_seconds <= 0:
            raise ValueError("The Gemini API timeout must be greater than zero.")
        parsed_url = urlsplit(self.base_url)
        if (
            parsed_url.scheme != "https"
            or not parsed_url.netloc
            or parsed_url.username
            or parsed_url.password
            or parsed_url.query
            or parsed_url.fragment
        ):
            raise ValueError("The Gemini base URL must be a valid HTTPS URL.")
        object.__setattr__(self, "base_url", self.base_url.rstrip("/"))
        for price in (
            self.input_usd_per_million_tokens,
            self.output_usd_per_million_tokens,
        ):
            if price is not None and (
                not math.isfinite(price) or price < 0
            ):
                raise ValueError("Token prices must be finite and non-negative.")


class GenerateUsageMetadata(Protocol):
    prompt_token_count: int | None
    candidates_token_count: int | None


class GenerateResponse(Protocol):
    text: str | None
    usage_metadata: GenerateUsageMetadata | None


class EmbeddingValue(Protocol):
    values: Sequence[float] | None


class EmbeddingResponse(Protocol):
    embeddings: Sequence[EmbeddingValue] | None


class AsyncModels(Protocol):
    async def generate_content(
        self,
        *,
        model: str,
        contents: str,
        config: types.GenerateContentConfig,
    ) -> GenerateResponse: ...

    async def embed_content(
        self,
        *,
        model: str,
        contents: list[str],
        config: types.EmbedContentConfig | None = None,
    ) -> EmbeddingResponse: ...


class AsyncClient(Protocol):
    models: AsyncModels


class GeminiSdkClient(Protocol):
    aio: AsyncClient


class GeminiClientError(RuntimeError):
    """A safe, user-displayable failure from the model provider boundary."""


class LanguageModelClient(Protocol):
    async def generate(
        self,
        *,
        system_instruction: str,
        user_content: str,
        stage: str,
    ) -> ModelResult: ...


class GeminiClient:
    def __init__(
        self,
        config: GeminiClientConfig,
        *,
        sdk_client: GeminiSdkClient | None = None,
    ) -> None:
        self._config = config
        self._sdk_client = sdk_client or genai.Client(
            api_key=config.api_key,
            http_options=types.HttpOptions(
                base_url=config.base_url,
                timeout=int(config.timeout_seconds * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    async def generate(
        self,
        *,
        system_instruction: str,
        user_content: str,
        stage: str,
    ) -> ModelResult:
        request = {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"role": "user", "parts": [{"text": user_content}]}],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": MAX_OUTPUT_TOKENS,
            },
        }
        self._validate_request_size(request)
        try:
            response = await self._sdk_client.aio.models.generate_content(
                model=self._config.model,
                contents=user_content,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.2,
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                ),
            )
        except (errors.APIError, httpx.HTTPError) as error:
            status_code = error.code if isinstance(error, errors.APIError) else None
            if status_code == 429:
                raise GeminiClientError(
                    "The FDE Gemini rate limit or monthly budget was reached; "
                    "check usage before retrying (HTTP 429)."
                ) from error
            if status_code is not None:
                raise GeminiClientError(
                    f"Gemini returned HTTP {status_code}."
                ) from error
            raise GeminiClientError(
                "The Gemini request could not be completed."
            ) from error

        text = response.text
        if not isinstance(text, str) or not text.strip():
            raise GeminiClientError("Gemini returned no usable answer.")
        usage = self._extract_usage(response.usage_metadata, stage)
        return ModelResult(text=text.strip(), usage=usage)

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if len(texts) > MAX_EMBEDDING_BATCH_SIZE:
            raise GeminiClientError(
                "An embedding request can contain no more than 100 texts."
            )
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise GeminiClientError("Embedding inputs must be non-empty text.")
        request = {
            "model": f"models/{self._config.embedding_model}",
            "content": [
                {"parts": [{"text": text}]}
                for text in texts
            ],
        }
        self._validate_request_size(request)
        try:
            response = await self._sdk_client.aio.models.embed_content(
                model=self._config.embedding_model,
                contents=list(texts),
                config=types.EmbedContentConfig(
                    output_dimensionality=self._config.embedding_dimensions
                ),
            )
        except (errors.APIError, httpx.HTTPError) as error:
            status_code = error.code if isinstance(error, errors.APIError) else None
            if status_code == 429:
                raise GeminiClientError(
                    "The FDE Gemini rate limit or monthly budget was reached; "
                    "check usage before retrying (HTTP 429)."
                ) from error
            if status_code is not None:
                raise GeminiClientError(
                    f"Gemini returned HTTP {status_code}."
                ) from error
            raise GeminiClientError(
                "The Gemini embedding request could not be completed."
            ) from error

        embeddings = response.embeddings
        if embeddings is None or len(embeddings) != len(texts):
            raise GeminiClientError(
                "Gemini returned a different number of embeddings than requested."
            )
        vectors: list[list[float]] = []
        for embedding in embeddings:
            if embedding.values is None or not embedding.values:
                raise GeminiClientError("Gemini returned an empty embedding.")
            vector = list(embedding.values)
            if len(vector) != self._config.embedding_dimensions:
                raise GeminiClientError(
                    "Gemini returned an embedding with an unexpected dimension."
                )
            vectors.append(vector)
        return vectors

    @staticmethod
    def _validate_request_size(request: dict[str, object]) -> None:
        encoded_request = json.dumps(
            request,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        if len(encoded_request) > MAX_REQUEST_BYTES:
            raise GeminiClientError(
                "The Gemini request exceeds the provider's 200 KB limit."
            )

    def _extract_usage(
        self,
        metadata: GenerateUsageMetadata | None,
        stage: str,
    ) -> ModelUsage:
        if metadata is None:
            raise GeminiClientError(
                "Gemini response omitted valid usage metadata."
            )
        input_tokens = metadata.prompt_token_count
        output_tokens = metadata.candidates_token_count
        if (
            not isinstance(input_tokens, int)
            or not isinstance(output_tokens, int)
            or input_tokens < 0
            or output_tokens < 0
        ):
            raise GeminiClientError(
                "Gemini response omitted valid usage metadata."
            )

        input_price = self._config.input_usd_per_million_tokens
        output_price = self._config.output_usd_per_million_tokens
        estimated_cost = None
        if input_price is not None and output_price is not None:
            estimated_cost = (
                input_tokens * input_price + output_tokens * output_price
            ) / 1_000_000

        return ModelUsage(
            model=self._config.model,
            stage=stage,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=estimated_cost,
        )

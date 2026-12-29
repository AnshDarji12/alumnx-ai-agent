from dataclasses import dataclass
import math
import os
from typing import Mapping, Protocol

import httpx


@dataclass(frozen=True)
class GatewayUsage:
    model: str
    stage: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float | None


@dataclass(frozen=True)
class GatewayResult:
    text: str
    usage: GatewayUsage


@dataclass(frozen=True)
class GeminiGatewayConfig:
    api_key: str
    model: str = "gemini-2.5-flash"
    input_usd_per_million_tokens: float | None = None
    output_usd_per_million_tokens: float | None = None
    timeout_seconds: float = 30

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str] | None = None,
    ) -> "GeminiGatewayConfig | None":
        settings = os.environ if environment is None else environment
        api_key = settings.get("GEMINI_API_KEY", "").strip()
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
            model=settings.get("GEMINI_MODEL", "gemini-2.5-flash").strip(),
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
        if self.timeout_seconds <= 0:
            raise ValueError("The gateway timeout must be greater than zero.")
        for price in (
            self.input_usd_per_million_tokens,
            self.output_usd_per_million_tokens,
        ):
            if price is not None and (
                not math.isfinite(price) or price < 0
            ):
                raise ValueError("Token prices must be finite and non-negative.")


class LLMGatewayError(RuntimeError):
    """A safe, user-displayable failure from the model provider boundary."""


class LLMGateway(Protocol):
    async def generate(
        self,
        *,
        system_instruction: str,
        user_content: str,
        stage: str,
    ) -> GatewayResult: ...


class GeminiGateway:
    def __init__(
        self,
        config: GeminiGatewayConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._config = config
        self._transport = transport

    async def generate(
        self,
        *,
        system_instruction: str,
        user_content: str,
        stage: str,
    ) -> GatewayResult:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self._config.model}:generateContent"
        )
        body = {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"role": "user", "parts": [{"text": user_content}]}],
            "generationConfig": {"temperature": 0.2},
        }

        try:
            async with httpx.AsyncClient(
                timeout=self._config.timeout_seconds,
                transport=self._transport,
            ) as client:
                response = await client.post(
                    url,
                    headers={"x-goog-api-key": self._config.api_key},
                    json=body,
                )
        except httpx.HTTPError as error:
            raise LLMGatewayError("The Gemini request could not be completed.") from error

        if response.is_error:
            raise LLMGatewayError(
                f"Gemini returned HTTP {response.status_code}."
            )

        try:
            payload = response.json()
        except ValueError as error:
            raise LLMGatewayError("Gemini returned an invalid response.") from error
        if not isinstance(payload, dict):
            raise LLMGatewayError("Gemini returned an invalid response.")

        text = self._extract_text(payload)
        usage = self._extract_usage(payload, stage)
        return GatewayResult(text=text, usage=usage)

    def _extract_text(self, payload: dict[str, object]) -> str:
        try:
            candidates = payload["candidates"]
            if not isinstance(candidates, list) or not candidates:
                raise ValueError
            candidate = candidates[0]
            if not isinstance(candidate, dict):
                raise ValueError
            content = candidate["content"]
            if not isinstance(content, dict):
                raise ValueError
            parts = content["parts"]
            if not isinstance(parts, list):
                raise ValueError
            text = "\n".join(
                part["text"]
                for part in parts
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ).strip()
        except (KeyError, ValueError) as error:
            raise LLMGatewayError("Gemini returned no usable answer.") from error
        if not text:
            raise LLMGatewayError("Gemini returned no usable answer.")
        return text

    def _extract_usage(
        self,
        payload: dict[str, object],
        stage: str,
    ) -> GatewayUsage:
        try:
            metadata = payload["usageMetadata"]
            if not isinstance(metadata, dict):
                raise ValueError
            input_tokens = int(metadata["promptTokenCount"])
            output_tokens = int(metadata["candidatesTokenCount"])
            if input_tokens < 0 or output_tokens < 0:
                raise ValueError
        except (KeyError, TypeError, ValueError) as error:
            raise LLMGatewayError(
                "Gemini response omitted valid usage metadata."
            ) from error

        input_price = self._config.input_usd_per_million_tokens
        output_price = self._config.output_usd_per_million_tokens
        estimated_cost = None
        if input_price is not None and output_price is not None:
            estimated_cost = (
                input_tokens * input_price + output_tokens * output_price
            ) / 1_000_000

        return GatewayUsage(
            model=self._config.model,
            stage=stage,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=estimated_cost,
        )

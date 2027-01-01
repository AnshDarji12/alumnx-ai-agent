import contextvars
from collections.abc import Mapping
from dataclasses import dataclass
import json
import logging
import math
import os
import re
from time import perf_counter
from typing import Any, Literal
from uuid import UUID, uuid4


_request_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "request_id",
    default=None,
)
_logger = logging.getLogger("alumnx_agent.http")
_event_logger = logging.getLogger("alumnx_agent.events")
_SAFE_LABEL = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_langsmith_sink: "LangSmithTelemetry | None" = None


class LangSmithTelemetry:
    def __init__(self, client: Any, run_tree_type: Any, project_name: str) -> None:
        self._client = client
        self._run_tree_type = run_tree_type
        self._project_name = project_name

    def emit(self, event: "AgentEvent") -> None:
        inputs: dict[str, Any] = {"stage": event.stage}
        outputs: dict[str, Any] = {"outcome": event.outcome}
        metadata: dict[str, Any] = {"component": "alumnx_agent"}
        for key in ("route", "category"):
            value = getattr(event, key)
            if value is not None:
                inputs[key] = value
                metadata[key] = value
        for key in (
            "duration_ms",
            "input_tokens",
            "output_tokens",
            "estimated_cost_usd",
            "cache_hit",
            "error_code",
        ):
            value = getattr(event, key)
            if value is not None:
                outputs[key] = value

        run = self._run_tree_type(
            name=f"agent_{event.stage}",
            run_type="chain",
            inputs=inputs,
            extra={"metadata": metadata},
            ls_client=self._client,
            project_name=self._project_name,
        )
        run.post()
        run.end(outputs=outputs)
        run.patch()

    def flush(self) -> None:
        self._client.flush()


def configure_langsmith(environment: Mapping[str, str] | None = None) -> None:
    """Enable explicit metadata-only tracing when configured."""
    global _langsmith_sink
    settings = os.environ if environment is None else environment
    enabled = settings.get("ALUMNX_LANGSMITH_ENABLED", "").strip().casefold()
    if enabled != "true":
        _langsmith_sink = None
        return

    api_key = settings.get("LANGSMITH_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "LANGSMITH_API_KEY is required when ALUMNX_LANGSMITH_ENABLED=true."
        )
    project_name = settings.get("LANGSMITH_PROJECT", "alumnx-agent").strip()
    if not project_name:
        raise ValueError("LANGSMITH_PROJECT must not be empty.")

    from langsmith import Client
    from langsmith.run_trees import RunTree

    _langsmith_sink = LangSmithTelemetry(
        Client(api_key=api_key),
        RunTree,
        project_name,
    )


def flush_langsmith() -> None:
    if _langsmith_sink is not None:
        _langsmith_sink.flush()


@dataclass(frozen=True)
class AgentEvent:
    """Privacy-safe, structured telemetry for one agent pipeline stage."""

    stage: str
    outcome: Literal["success", "failure", "skipped"]
    route: str | None = None
    category: str | None = None
    duration_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: float | None = None
    cache_hit: bool | None = None
    error_code: str | None = None
    conversation_id: UUID | None = None

    def __post_init__(self) -> None:
        for field_name, value in (
            ("stage", self.stage),
            ("route", self.route),
            ("category", self.category),
            ("error_code", self.error_code),
        ):
            if value is not None and not _SAFE_LABEL.fullmatch(value):
                raise ValueError(f"{field_name} must be a safe lowercase label.")
        if self.outcome not in {"success", "failure", "skipped"}:
            raise ValueError("outcome must be success, failure, or skipped.")
        if self.duration_ms is not None and (
            not math.isfinite(self.duration_ms) or self.duration_ms < 0
        ):
            raise ValueError("duration_ms must be finite and non-negative.")
        for field_name, value in (
            ("input_tokens", self.input_tokens),
            ("output_tokens", self.output_tokens),
        ):
            if value is not None and (not isinstance(value, int) or value < 0):
                raise ValueError(f"{field_name} must be a non-negative integer.")
        if self.estimated_cost_usd is not None and (
            not math.isfinite(self.estimated_cost_usd)
            or self.estimated_cost_usd < 0
        ):
            raise ValueError(
                "estimated_cost_usd must be finite and non-negative."
            )


def emit_agent_event(event: AgentEvent) -> None:
    """Emit allowlisted stage metadata; event contracts intentionally exclude content."""
    payload: dict[str, Any] = {
        "event": "agent_stage",
        "request_id": current_request_id(),
        "stage": event.stage,
        "outcome": event.outcome,
    }
    for key in (
        "route",
        "category",
        "duration_ms",
        "input_tokens",
        "output_tokens",
        "estimated_cost_usd",
        "cache_hit",
        "error_code",
        "conversation_id",
    ):
        value = getattr(event, key)
        if value is not None:
            payload[key] = str(value) if isinstance(value, UUID) else value
    _event_logger.info(
        json.dumps(payload, separators=(",", ":"), sort_keys=True)
    )
    if _langsmith_sink is not None:
        try:
            _langsmith_sink.emit(event)
        except Exception as error:
            _event_logger.warning(
                json.dumps(
                    {
                        "event": "langsmith_submission_failed",
                        "error_type": type(error).__name__,
                    },
                    separators=(",", ":"),
                    sort_keys=True,
                )
            )


def current_request_id() -> str | None:
    return _request_id.get()


class RequestContextMiddleware:
    def __init__(self, app: Any) -> None:
        self._app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        request_id = str(uuid4())
        scope.setdefault("state", {})["request_id"] = request_id
        context_token = _request_id.set(request_id)
        started = perf_counter()
        status_code = 500

        async def send_with_request_id(message: dict[str, Any]) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", request_id.encode("ascii")))
                message["headers"] = headers
            await send(message)

        try:
            await self._app(scope, receive, send_with_request_id)
        finally:
            duration_ms = round((perf_counter() - started) * 1000, 2)
            route = scope.get("route")
            path_template = getattr(route, "path", "unmatched")
            _logger.info(
                json.dumps(
                    {
                        "event": "http_request",
                        "request_id": request_id,
                        "method": scope.get("method"),
                        "route": path_template,
                        "status_code": status_code,
                        "duration_ms": duration_ms,
                    },
                    separators=(",", ":"),
                    sort_keys=True,
                )
            )
            _request_id.reset(context_token)

import asyncio
import json
import logging
from typing import Any
from uuid import uuid4

import pytest

from alumnx_agent.observability.telemetry import (
    AgentEvent,
    LangSmithTelemetry,
    RequestContextMiddleware,
    configure_langsmith,
    emit_agent_event,
)


def test_agent_event_logs_allowlisted_metadata_without_message_content(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="alumnx_agent.events")
    conversation_id = uuid4()

    emit_agent_event(
        AgentEvent(
            stage="answer_generation",
            outcome="success",
            route="knowledge",
            category="programs",
            duration_ms=25.5,
            input_tokens=100,
            output_tokens=20,
            estimated_cost_usd=0.001,
            conversation_id=conversation_id,
        )
    )

    payload = json.loads(caplog.records[0].message)
    assert payload == {
        "category": "programs",
        "conversation_id": str(conversation_id),
        "duration_ms": 25.5,
        "estimated_cost_usd": 0.001,
        "event": "agent_stage",
        "input_tokens": 100,
        "output_tokens": 20,
        "outcome": "success",
        "request_id": None,
        "route": "knowledge",
        "stage": "answer_generation",
    }
    assert "message" not in payload
    assert "prompt" not in payload


def test_langsmith_trace_payload_excludes_private_content_and_identifiers() -> None:
    class FakeRunTree:
        instances: list["FakeRunTree"] = []

        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.outputs: dict[str, Any] | None = None
            self.instances.append(self)

        def post(self) -> None:
            return None

        def end(self, *, outputs: dict[str, Any]) -> None:
            self.outputs = outputs

        def patch(self) -> None:
            return None

    conversation_id = uuid4()
    client = object()
    sink = LangSmithTelemetry(client, FakeRunTree, "test-project")
    sink.emit(
        AgentEvent(
            stage="answer_generation",
            outcome="success",
            route="knowledge_base",
            category="programs",
            input_tokens=80,
            output_tokens=20,
            conversation_id=conversation_id,
        )
    )

    assert FakeRunTree.instances[0].kwargs["inputs"] == {
        "stage": "answer_generation",
        "route": "knowledge_base",
        "category": "programs",
    }
    assert FakeRunTree.instances[0].kwargs["ls_client"] is client
    assert FakeRunTree.instances[0].outputs == {
        "outcome": "success",
        "input_tokens": 80,
        "output_tokens": 20,
    }
    assert str(conversation_id) not in repr(FakeRunTree.instances[0].kwargs)


def test_langsmith_is_disabled_unless_explicitly_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("alumnx_agent.observability.telemetry._langsmith_sink", object())

    configure_langsmith({})

    from alumnx_agent.observability import telemetry as observability

    assert observability._langsmith_sink is None
    with pytest.raises(RuntimeError, match="LANGSMITH_API_KEY"):
        configure_langsmith({"ALUMNX_LANGSMITH_ENABLED": "true"})


def test_agent_event_inherits_middleware_request_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="alumnx_agent.events")

    async def app(scope: Any, receive: Any, send: Any) -> None:
        emit_agent_event(
            AgentEvent(stage="routing", outcome="success", route="knowledge")
        )
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send(
            {
                "type": "http.response.body",
                "body": b"ok",
                "more_body": False,
            }
        )

    async def run_request() -> tuple[list[dict[str, Any]], dict[str, Any]]:
        sent: list[dict[str, Any]] = []

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message: dict[str, Any]) -> None:
            sent.append(message)

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/chat",
            "headers": [],
            "state": {},
        }
        await RequestContextMiddleware(app)(scope, receive, send)
        return sent, scope

    sent, scope = asyncio.run(run_request())
    response_headers = dict(sent[0]["headers"])
    payload = json.loads(caplog.records[0].message)

    assert payload["request_id"] == scope["state"]["request_id"]
    assert response_headers[b"x-request-id"].decode() == payload["request_id"]


@pytest.mark.parametrize(
    ("stage", "route", "category", "error_code"),
    [
        ("raw user message", None, None, None),
        ("routing", "private@example.com", None, None),
        ("routing", None, "hello world", None),
        ("routing", None, None, "provider failed with token secret"),
    ],
)
def test_agent_event_rejects_unstructured_or_sensitive_labels(
    stage: str,
    route: str | None,
    category: str | None,
    error_code: str | None,
) -> None:
    with pytest.raises(ValueError):
        AgentEvent(
            stage=stage,
            outcome="failure",
            route=route,
            category=category,
            error_code=error_code,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("duration_ms", -1.0),
        ("input_tokens", -1),
        ("output_tokens", -1),
        ("estimated_cost_usd", -0.01),
        ("estimated_cost_usd", float("nan")),
    ],
)
def test_agent_event_rejects_invalid_metrics(field: str, value: float | int) -> None:
    with pytest.raises(ValueError):
        AgentEvent(stage="routing", outcome="success", **{field: value})

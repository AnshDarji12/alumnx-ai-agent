from typing import Protocol
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    stage: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)


class ChatReply(BaseModel):
    model_config = ConfigDict(frozen=True)

    conversation_id: str
    answer: str
    sources: list[str] = Field(default_factory=list)
    usage: ChatUsage | None = None


class ChatAgent(Protocol):
    async def reply(self, message: str, conversation_id: str | None) -> ChatReply: ...


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: str | None = None

    @field_validator("message")
    @classmethod
    def message_must_contain_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Message must contain non-whitespace text.")
        return value


def create_app(
    agent: ChatAgent | None = None,
    allowed_origins: list[str] | None = None,
) -> FastAPI:
    app = FastAPI(title="Alumnx AI Agent API", version="0.1.0")
    app.state.agent = agent

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins or [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.get("/healthz")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/v1/chat", response_model=ChatReply)
    async def chat(request: ChatRequest) -> ChatReply:
        configured_agent: ChatAgent | None = app.state.agent
        if configured_agent is None:
            raise HTTPException(
                status_code=503,
                detail="The agent is not configured.",
            )
        return await configured_agent.reply(
            request.message,
            request.conversation_id or str(uuid4()),
        )

    return app

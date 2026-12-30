from datetime import datetime
from typing import Literal, Protocol
from uuid import UUID, uuid4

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


class ConversationUsageStage(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    stage: str
    requests: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)


class ConversationUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    conversation_id: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)
    stages: list[ConversationUsageStage] = Field(default_factory=list)


class ChatReply(BaseModel):
    model_config = ConfigDict(frozen=True)

    conversation_id: str
    answer: str
    sources: list[str] = Field(default_factory=list)
    usage: ChatUsage | None = None
    conversation_usage: ConversationUsage | None = None


class ConversationMessage(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Literal["user", "assistant"]
    content: str
    sources: list[str] = Field(default_factory=list)
    usage: ChatUsage | None = None
    created_at: datetime | None = None


class ConversationHistory(BaseModel):
    model_config = ConfigDict(frozen=True)

    conversation_id: str
    messages: list[ConversationMessage]
    usage: ConversationUsage


class ChatAgent(Protocol):
    async def reply(self, message: str, conversation_id: str | None) -> ChatReply: ...


class ConversationRepository(Protocol):
    async def get_conversation_usage(
        self,
        conversation_id: str,
    ) -> ConversationUsage: ...

    async def get_conversation_messages(
        self,
        conversation_id: str,
    ) -> list[ConversationMessage] | None: ...


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: UUID | None = None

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
    conversation_repository: ConversationRepository | None = None,
) -> FastAPI:
    app = FastAPI(title="Alumnx AI Agent API", version="0.1.0")
    app.state.agent = agent
    app.state.conversation_repository = conversation_repository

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
        reply = await configured_agent.reply(
            request.message,
            str(request.conversation_id or uuid4()),
        )
        repository: ConversationRepository | None = app.state.conversation_repository
        if repository is None:
            return reply
        usage = await repository.get_conversation_usage(reply.conversation_id)
        return reply.model_copy(update={"conversation_usage": usage})

    @app.get(
        "/api/v1/conversations/{conversation_id}",
        response_model=ConversationHistory,
    )
    async def conversation_history(conversation_id: UUID) -> ConversationHistory:
        repository: ConversationRepository | None = app.state.conversation_repository
        if repository is None:
            raise HTTPException(
                status_code=503,
                detail="Conversation persistence is not configured.",
            )
        conversation_id_text = str(conversation_id)
        messages = await repository.get_conversation_messages(
            conversation_id_text
        )
        if messages is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        usage = await repository.get_conversation_usage(conversation_id_text)
        return ConversationHistory(
            conversation_id=conversation_id_text,
            messages=messages,
            usage=usage,
        )

    return app

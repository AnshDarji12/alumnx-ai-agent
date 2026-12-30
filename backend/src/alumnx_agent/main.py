from collections.abc import Mapping
import os

from fastapi import FastAPI

from alumnx_agent.api import create_app
from alumnx_agent.runtime import create_database_backed_app


def parse_allowed_origins(value: str | None) -> list[str] | None:
    if value is None:
        return None
    origins = [origin.strip() for origin in value.split(",") if origin.strip()]
    return origins or None


def create_application(environment: Mapping[str, str] | None = None) -> FastAPI:
    settings = os.environ if environment is None else environment
    configured_values = (
        "DATABASE_URL",
        "GEMINI_FDE_TALENT_HUNT_KEY",
        "ALUMNX_KB_DOCUMENT_VERSION",
    )
    if not any(settings.get(name, "").strip() for name in configured_values):
        return create_app(
            allowed_origins=parse_allowed_origins(
                settings.get("ALLOWED_ORIGINS")
            )
        )
    return create_database_backed_app(
        environment=settings,
        allowed_origins=parse_allowed_origins(
            settings.get("ALLOWED_ORIGINS")
        ),
    )


app = create_application()

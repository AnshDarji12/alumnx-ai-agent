import os

from alumnx_agent.api import create_app


def parse_allowed_origins(value: str | None) -> list[str] | None:
    if value is None:
        return None
    origins = [origin.strip() for origin in value.split(",") if origin.strip()]
    return origins or None


app = create_app(
    allowed_origins=parse_allowed_origins(os.environ.get("ALLOWED_ORIGINS"))
)

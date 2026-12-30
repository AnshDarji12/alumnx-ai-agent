from dataclasses import dataclass, field
import ipaddress
import os
from typing import Mapping
from urllib.parse import urlsplit

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)


_LOCAL_HOSTS = {
    "localhost",
    "localhost.localdomain",
    "host.docker.internal",
    "0.0.0.0",
}


@dataclass(frozen=True)
class DatabaseConfig:
    url: str = field(repr=False)

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str] | None = None,
    ) -> "DatabaseConfig":
        settings = os.environ if environment is None else environment
        url = settings.get("DATABASE_URL", "").strip()
        if not url:
            raise RuntimeError(
                "DATABASE_URL must point to the hosted development or "
                "production PostgreSQL database."
            )

        parsed_url = urlsplit(url)
        if (
            parsed_url.scheme not in {
                "postgres",
                "postgresql",
                "postgresql+psycopg",
            }
            or not parsed_url.hostname
        ):
            raise ValueError(
                "DATABASE_URL must be a hosted PostgreSQL connection URL."
            )

        hostname = parsed_url.hostname.rstrip(".").lower()
        try:
            is_loopback = ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            is_loopback = False
        if hostname in _LOCAL_HOSTS or is_loopback:
            raise ValueError(
                "DATABASE_URL must use a hosted PostgreSQL database; "
                "local database hosts are not allowed."
            )

        return cls(url=url)

    @property
    def async_url(self) -> str:
        if self.url.startswith("postgres://"):
            return self.url.replace("postgres://", "postgresql+psycopg://", 1)
        if self.url.startswith("postgresql://"):
            return self.url.replace(
                "postgresql://",
                "postgresql+psycopg://",
                1,
            )
        return self.url


def create_database_engine(config: DatabaseConfig) -> AsyncEngine:
    return create_async_engine(config.async_url, pool_pre_ping=True)


def create_session_factory(
    engine: AsyncEngine,
) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)

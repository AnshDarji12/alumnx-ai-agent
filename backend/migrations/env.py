from alembic import context

from alumnx_agent.persistence.database import DatabaseConfig, create_database_engine
from alumnx_agent.persistence.db_models import Base


config = context.config
database_config = DatabaseConfig.from_environment()
target_metadata = Base.metadata


def run_migrations_offline() -> None:
    context.configure(
        url=database_config.async_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    connectable = create_database_engine(database_config)
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    import asyncio

    asyncio.run(run_migrations_online())

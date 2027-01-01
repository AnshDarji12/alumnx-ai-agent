from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory


def test_migration_revision_ids_fit_alembic_version_column() -> None:
    backend_dir = Path(__file__).parents[1]
    config = Config(str(backend_dir / "alembic.ini"))
    config.set_main_option("script_location", str(backend_dir / "migrations"))
    revisions = ScriptDirectory.from_config(config).walk_revisions()

    assert revisions
    assert all(len(revision.revision) <= 32 for revision in revisions)
    assert ScriptDirectory.from_config(config).get_current_head() == (
        "0008_estimated_model_budget"
    )

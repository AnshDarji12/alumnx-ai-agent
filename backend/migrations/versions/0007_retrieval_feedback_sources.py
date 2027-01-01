"""Attribute human ratings to retrieved Knowledge Base sources.

Revision ID: 0007_retrieval_feedback_sources
Revises: 0006_analytics_events
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0007_retrieval_feedback_sources"
down_revision = "0006_analytics_events"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "feedback_events",
        sa.Column(
            "retrieval_sources",
            postgresql.JSONB(),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
    )


def downgrade() -> None:
    op.drop_column("feedback_events", "retrieval_sources")

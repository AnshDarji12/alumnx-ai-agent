"""Persist privacy-safe interaction analytics.

Revision ID: 0006_analytics_events
Revises: 0005_feedback_events
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0006_analytics_events"
down_revision = "0005_feedback_events"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "interaction_events",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "conversation_id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),
        sa.Column("route", sa.String(length=32), nullable=False),
        sa.Column("category", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "route IN ('greeting', 'knowledge_base', 'resume', 'job_search', 'feedback')",
            name="ck_interaction_events_route",
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_interaction_events_created_at",
        "interaction_events",
        ["created_at"],
    )
    op.create_index(
        "ix_interaction_events_conversation_created",
        "interaction_events",
        ["conversation_id", "created_at"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_interaction_events_conversation_created",
        table_name="interaction_events",
    )
    op.drop_index(
        "ix_interaction_events_created_at",
        table_name="interaction_events",
    )
    op.drop_table("interaction_events")

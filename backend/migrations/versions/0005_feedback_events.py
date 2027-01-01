"""Add append-only conversation feedback events.

Revision ID: 0005_feedback_events
Revises: 0004_shared_rate_limits
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0005_feedback_events"
down_revision = "0004_shared_rate_limits"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "feedback_events",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "conversation_id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),
        sa.Column("source", sa.String(length=20), nullable=False),
        sa.Column("rating", sa.String(length=20), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "source IN ('HUMAN', 'AI_EVALUATED')",
            name="ck_feedback_events_source",
        ),
        sa.CheckConstraint(
            "rating IN ('Happy', 'Neutral', 'Not happy')",
            name="ck_feedback_events_rating",
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_feedback_events_conversation_created",
        "feedback_events",
        ["conversation_id", "created_at"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_feedback_events_conversation_created",
        table_name="feedback_events",
    )
    op.drop_table("feedback_events")

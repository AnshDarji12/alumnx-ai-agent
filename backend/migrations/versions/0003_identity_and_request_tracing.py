"""Add conversation ownership and request correlation.

Revision ID: 0003_identity_req_trace
Revises: 0002_conversations_and_usage
"""
from alembic import op
import sqlalchemy as sa


revision = "0003_identity_req_trace"
down_revision = "0002_conversations_and_usage"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "conversations",
        sa.Column("owner_id", sa.String(length=255), nullable=True),
    )
    op.create_index(
        "ix_conversations_owner_id",
        "conversations",
        ["owner_id"],
    )
    op.add_column(
        "usage_events",
        sa.Column("request_id", sa.Uuid(), nullable=True),
    )
    op.create_index(
        "ix_usage_events_request_id",
        "usage_events",
        ["request_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_usage_events_request_id", table_name="usage_events")
    op.drop_column("usage_events", "request_id")
    op.drop_index("ix_conversations_owner_id", table_name="conversations")
    op.drop_column("conversations", "owner_id")

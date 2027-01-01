"""Add shared fixed-window rate-limit buckets.

Revision ID: 0004_shared_rate_limits
Revises: 0003_identity_req_trace
"""
from alembic import op
import sqlalchemy as sa


revision = "0004_shared_rate_limits"
down_revision = "0003_identity_req_trace"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "rate_limit_buckets",
        sa.Column("bucket_hash", sa.String(length=64), nullable=False),
        sa.Column("window_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("request_count", sa.Integer(), nullable=False),
        sa.Column(
            "last_used_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "request_count >= 1",
            name="ck_rate_limit_buckets_positive_count",
        ),
        sa.PrimaryKeyConstraint("bucket_hash"),
    )


def downgrade() -> None:
    op.drop_table("rate_limit_buckets")

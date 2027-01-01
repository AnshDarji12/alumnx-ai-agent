"""Add shared monthly estimated model-budget reservations.

Revision ID: 0008_estimated_model_budget
Revises: 0007_retrieval_feedback_sources
"""
from alembic import op
import sqlalchemy as sa


revision = "0008_estimated_model_budget"
down_revision = "0007_retrieval_feedback_sources"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "model_budget_periods",
        sa.Column("month_start", sa.Date(), nullable=False),
        sa.Column(
            "reserved_usd",
            sa.Numeric(18, 12),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "reserved_usd >= 0",
            name="ck_model_budget_periods_nonnegative_reserved",
        ),
        sa.PrimaryKeyConstraint("month_start"),
    )
    op.create_table(
        "model_budget_reservations",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column(
            "month_start",
            sa.Date(),
            nullable=False,
        ),
        sa.Column("reserved_usd", sa.Numeric(18, 12), nullable=False),
        sa.Column("actual_usd", sa.Numeric(18, 12), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("settled_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "reserved_usd >= 0 AND (actual_usd IS NULL OR actual_usd >= 0)",
            name="ck_model_budget_reservations_nonnegative_cost",
        ),
        sa.ForeignKeyConstraint(
            ["month_start"],
            ["model_budget_periods.month_start"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_model_budget_reservations_month_created",
        "model_budget_reservations",
        ["month_start", "created_at"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_model_budget_reservations_month_created",
        table_name="model_budget_reservations",
    )
    op.drop_table("model_budget_reservations")
    op.drop_table("model_budget_periods")

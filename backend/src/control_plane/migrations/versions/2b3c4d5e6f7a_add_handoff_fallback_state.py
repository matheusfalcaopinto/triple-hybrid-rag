# ruff: noqa
"""add handoff fallback state

Revision ID: 2b3c4d5e6f7a
Revises: 1a2b3c4d5e6f
Create Date: 2026-08-25 00:30:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

import control_plane.db.models.base


revision: str = "2b3c4d5e6f7a"
down_revision: str | None = "1a2b3c4d5e6f"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "handoff_requests",
        sa.Column("fallback_status", sa.String(length=32), nullable=False, server_default="pending"),
    )
    op.add_column(
        "handoff_requests",
        sa.Column("fallback_attempts", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "handoff_requests",
        sa.Column(
            "fallback_result",
            control_plane.db.models.base.JSONB(),
            nullable=True,
        ),
    )
    op.add_column("handoff_requests", sa.Column("fallback_last_error", sa.String(length=255), nullable=True))
    op.add_column(
        "handoff_requests",
        sa.Column("fallback_next_attempt_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column("handoff_requests", sa.Column("fallback_started_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("handoff_requests", sa.Column("fallback_completed_at", sa.DateTime(timezone=True), nullable=True))
    op.create_index("ix_handoff_requests_fallback_status", "handoff_requests", ["fallback_status"])
    op.create_index(
        "ix_handoff_requests_fallback_next_attempt_at",
        "handoff_requests",
        ["fallback_next_attempt_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_handoff_requests_fallback_next_attempt_at", table_name="handoff_requests")
    op.drop_index("ix_handoff_requests_fallback_status", table_name="handoff_requests")
    op.drop_column("handoff_requests", "fallback_completed_at")
    op.drop_column("handoff_requests", "fallback_started_at")
    op.drop_column("handoff_requests", "fallback_next_attempt_at")
    op.drop_column("handoff_requests", "fallback_last_error")
    op.drop_column("handoff_requests", "fallback_result")
    op.drop_column("handoff_requests", "fallback_attempts")
    op.drop_column("handoff_requests", "fallback_status")

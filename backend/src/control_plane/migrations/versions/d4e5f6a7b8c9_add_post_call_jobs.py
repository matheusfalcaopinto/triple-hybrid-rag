# ruff: noqa
"""add post call jobs

Revision ID: d4e5f6a7b8c9
Revises: a9b7c6d5e4f3
Create Date: 2026-08-24 18:30:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "d4e5f6a7b8c9"
down_revision: Union[str, None] = "a9b7c6d5e4f3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "call_recordings",
        sa.Column("engine_recording_id", sa.String(length=128), nullable=True),
    )
    op.create_index(
        op.f("ix_call_recordings_engine_recording_id"),
        "call_recordings",
        ["engine_recording_id"],
        unique=True,
    )

    op.create_table(
        "post_call_jobs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("call_id", sa.String(length=36), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("mode", sa.String(length=32), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("max_attempts", sa.Integer(), nullable=False, server_default="3"),
        sa.Column("next_attempt_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("locked_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error", sa.String(length=255), nullable=True),
        sa.Column("processed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["call_id"], ["calls.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("call_id", name=op.f("uq_post_call_jobs_call_id")),
    )
    op.create_index(op.f("ix_post_call_jobs_locked_until"), "post_call_jobs", ["locked_until"])
    op.create_index(
        op.f("ix_post_call_jobs_next_attempt_at"),
        "post_call_jobs",
        ["next_attempt_at"],
    )
    op.create_index(op.f("ix_post_call_jobs_status"), "post_call_jobs", ["status"])


def downgrade() -> None:
    op.drop_index(op.f("ix_post_call_jobs_status"), table_name="post_call_jobs")
    op.drop_index(op.f("ix_post_call_jobs_next_attempt_at"), table_name="post_call_jobs")
    op.drop_index(op.f("ix_post_call_jobs_locked_until"), table_name="post_call_jobs")
    op.drop_table("post_call_jobs")
    op.drop_index(
        op.f("ix_call_recordings_engine_recording_id"),
        table_name="call_recordings",
    )
    op.drop_column("call_recordings", "engine_recording_id")

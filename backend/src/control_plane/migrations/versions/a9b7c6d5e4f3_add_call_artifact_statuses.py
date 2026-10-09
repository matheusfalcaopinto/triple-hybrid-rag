# ruff: noqa
"""add call artifact statuses

Revision ID: a9b7c6d5e4f3
Revises: f2d7c8a9e501
Create Date: 2026-08-24 16:45:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "a9b7c6d5e4f3"
down_revision: Union[str, None] = "f2d7c8a9e501"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "calls",
        sa.Column(
            "transcript_status",
            sa.String(length=32),
            nullable=False,
            server_default="pending",
        ),
    )
    op.add_column(
        "calls",
        sa.Column(
            "recording_status",
            sa.String(length=32),
            nullable=False,
            server_default="pending",
        ),
    )
    op.add_column(
        "calls",
        sa.Column(
            "post_call_status",
            sa.String(length=32),
            nullable=False,
            server_default="pending",
        ),
    )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "sqlite":
        with op.batch_alter_table("calls", recreate="always") as batch_op:
            batch_op.drop_column("post_call_status")
            batch_op.drop_column("recording_status")
            batch_op.drop_column("transcript_status")
    else:
        op.drop_column("calls", "post_call_status")
        op.drop_column("calls", "recording_status")
        op.drop_column("calls", "transcript_status")

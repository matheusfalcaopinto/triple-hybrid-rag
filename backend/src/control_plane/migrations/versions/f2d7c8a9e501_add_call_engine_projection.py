# ruff: noqa
"""add call engine projection

Revision ID: f2d7c8a9e501
Revises: cc09439d04d7
Create Date: 2026-08-24 16:30:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import control_plane.db.models.base


# revision identifiers, used by Alembic.
revision: str = "f2d7c8a9e501"
down_revision: Union[str, None] = "cc09439d04d7"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("ALTER TYPE call_provider ADD VALUE IF NOT EXISTS 'fake'")

    op.add_column("calls", sa.Column("product_call_id", sa.String(length=36), nullable=True))
    op.add_column("calls", sa.Column("engine_call_id", sa.String(length=36), nullable=True))
    op.add_column(
        "calls",
        sa.Column("projected_sequence", sa.Integer(), nullable=False, server_default="0"),
    )

    if bind.dialect.name != "sqlite":
        op.alter_column(
            "calls",
            "provider_call_sid",
            existing_type=sa.String(length=100),
            nullable=True,
        )

    op.create_index("ix_calls_product_call_id", "calls", ["product_call_id"], unique=True)
    op.create_index("ix_calls_engine_call_id", "calls", ["engine_call_id"], unique=True)

    op.create_table(
        "call_engine_event_inbox",
        sa.Column("event_id", sa.String(length=36), nullable=False),
        sa.Column("call_id", sa.String(length=36), nullable=True),
        sa.Column("product_call_id", sa.String(length=36), nullable=False),
        sa.Column("engine_call_id", sa.String(length=36), nullable=False),
        sa.Column("provider_call_sid", sa.String(length=100), nullable=True),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("sequence", sa.Integer(), nullable=False),
        sa.Column("tenant_id", sa.String(length=128), nullable=False),
        sa.Column("trace_id", sa.String(length=128), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("raw_event", control_plane.db.models.base.JSONB(), nullable=False),
        sa.Column("projection_status", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["call_id"], ["calls.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("event_id"),
        sa.UniqueConstraint(
            "engine_call_id",
            "sequence",
            name="uq_call_engine_event_inbox_engine_call_id_sequence",
        ),
    )
    op.create_index("ix_call_engine_event_inbox_call_id", "call_engine_event_inbox", ["call_id"])
    op.create_index(
        "ix_call_engine_event_inbox_engine_call_id",
        "call_engine_event_inbox",
        ["engine_call_id"],
    )
    op.create_index(
        "ix_call_engine_event_inbox_occurred_at",
        "call_engine_event_inbox",
        ["occurred_at"],
    )
    op.create_index(
        "ix_call_engine_event_inbox_product_call_id",
        "call_engine_event_inbox",
        ["product_call_id"],
    )
    op.create_index(
        "ix_call_engine_event_inbox_provider_call_sid",
        "call_engine_event_inbox",
        ["provider_call_sid"],
    )
    op.create_index(
        "ix_call_engine_event_inbox_tenant_id",
        "call_engine_event_inbox",
        ["tenant_id"],
    )


def downgrade() -> None:
    bind = op.get_bind()

    op.drop_index("ix_call_engine_event_inbox_tenant_id", table_name="call_engine_event_inbox")
    op.drop_index(
        "ix_call_engine_event_inbox_provider_call_sid",
        table_name="call_engine_event_inbox",
    )
    op.drop_index(
        "ix_call_engine_event_inbox_product_call_id",
        table_name="call_engine_event_inbox",
    )
    op.drop_index(
        "ix_call_engine_event_inbox_occurred_at",
        table_name="call_engine_event_inbox",
    )
    op.drop_index(
        "ix_call_engine_event_inbox_engine_call_id",
        table_name="call_engine_event_inbox",
    )
    op.drop_index("ix_call_engine_event_inbox_call_id", table_name="call_engine_event_inbox")
    op.drop_table("call_engine_event_inbox")

    op.drop_index("ix_calls_engine_call_id", table_name="calls")
    op.drop_index("ix_calls_product_call_id", table_name="calls")

    if bind.dialect.name == "sqlite":
        with op.batch_alter_table("calls", recreate="always") as batch_op:
            batch_op.drop_column("projected_sequence")
            batch_op.drop_column("engine_call_id")
            batch_op.drop_column("product_call_id")
    else:
        op.alter_column(
            "calls",
            "provider_call_sid",
            existing_type=sa.String(length=100),
            nullable=False,
        )
        op.drop_column("calls", "projected_sequence")
        op.drop_column("calls", "engine_call_id")
        op.drop_column("calls", "product_call_id")

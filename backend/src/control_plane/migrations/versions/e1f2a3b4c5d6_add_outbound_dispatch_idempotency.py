# ruff: noqa
"""add outbound dispatch idempotency

Revision ID: e1f2a3b4c5d6
Revises: d4e5f6a7b8c9
Create Date: 2026-08-24 19:30:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "e1f2a3b4c5d6"
down_revision: Union[str, None] = "d4e5f6a7b8c9"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    op.add_column(
        "calls",
        sa.Column("outbound_idempotency_key", sa.String(length=255), nullable=True),
    )
    op.add_column(
        "calls",
        sa.Column("outbound_request_fingerprint", sa.String(length=64), nullable=True),
    )
    op.add_column(
        "calls",
        sa.Column("outbound_dispatch_status", sa.String(length=32), nullable=True),
    )
    op.add_column(
        "calls",
        sa.Column("outbound_dispatch_error", sa.String(length=255), nullable=True),
    )
    op.add_column(
        "calls",
        sa.Column("outbound_dispatched_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(op.f("ix_calls_outbound_idempotency_key"), "calls", ["outbound_idempotency_key"])
    if bind.dialect.name == "sqlite":
        with op.batch_alter_table("calls", recreate="always") as batch_op:
            batch_op.create_unique_constraint(
                op.f("uq_calls_establishment_outbound_idempotency_key"),
                ["establishment_id", "outbound_idempotency_key"],
            )
    else:
        op.create_unique_constraint(
            op.f("uq_calls_establishment_outbound_idempotency_key"),
            "calls",
            ["establishment_id", "outbound_idempotency_key"],
        )
    op.create_index(
        op.f("ix_calls_outbound_dispatch_status"),
        "calls",
        ["outbound_dispatch_status"],
    )


def downgrade() -> None:
    bind = op.get_bind()
    op.drop_index(op.f("ix_calls_outbound_dispatch_status"), table_name="calls")
    if bind.dialect.name == "sqlite":
        with op.batch_alter_table("calls", recreate="always") as batch_op:
            batch_op.drop_constraint(
                op.f("uq_calls_establishment_outbound_idempotency_key"),
                type_="unique",
            )
    else:
        op.drop_constraint(
            op.f("uq_calls_establishment_outbound_idempotency_key"),
            "calls",
            type_="unique",
        )
    op.drop_index(op.f("ix_calls_outbound_idempotency_key"), table_name="calls")
    if bind.dialect.name == "sqlite":
        with op.batch_alter_table("calls", recreate="always") as batch_op:
            batch_op.drop_column("outbound_dispatched_at")
            batch_op.drop_column("outbound_dispatch_error")
            batch_op.drop_column("outbound_dispatch_status")
            batch_op.drop_column("outbound_request_fingerprint")
            batch_op.drop_column("outbound_idempotency_key")
    else:
        op.drop_column("calls", "outbound_dispatched_at")
        op.drop_column("calls", "outbound_dispatch_error")
        op.drop_column("calls", "outbound_dispatch_status")
        op.drop_column("calls", "outbound_request_fingerprint")
        op.drop_column("calls", "outbound_idempotency_key")

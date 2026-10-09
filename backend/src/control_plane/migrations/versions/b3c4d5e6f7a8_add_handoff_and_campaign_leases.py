# ruff: noqa
"""add handoff and campaign leases

Revision ID: b3c4d5e6f7a8
Revises: e1f2a3b4c5d6
Create Date: 2026-08-24 22:10:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "b3c4d5e6f7a8"
down_revision: Union[str, None] = "e1f2a3b4c5d6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("campaigns", sa.Column("provider", sa.String(length=32), nullable=False, server_default="twilio"))
    op.add_column("campaigns", sa.Column("channel", sa.String(length=32), nullable=False, server_default="pstn"))
    op.add_column("campaigns", sa.Column("profile_id", sa.String(length=64), nullable=True))
    op.add_column("campaigns", sa.Column("from_e164", sa.String(length=20), nullable=True))

    op.create_table(
        "operator_sessions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("establishment_id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("display_name", sa.String(length=255), nullable=True),
        sa.Column("current_handoff_id", sa.String(length=36), nullable=True),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["establishment_id"], ["establishments.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "establishment_id",
            "user_id",
            name="uq_operator_sessions_establishment_user",
        ),
    )
    op.create_index("ix_operator_sessions_establishment_id", "operator_sessions", ["establishment_id"])
    op.create_index("ix_operator_sessions_status", "operator_sessions", ["status"])
    op.create_index("ix_operator_sessions_user_id", "operator_sessions", ["user_id"])

    op.create_table(
        "handoff_requests",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("establishment_id", sa.String(length=36), nullable=False),
        sa.Column("call_id", sa.String(length=36), nullable=False),
        sa.Column("requested_by_user_id", sa.String(length=36), nullable=True),
        sa.Column("assigned_operator_user_id", sa.String(length=36), nullable=True),
        sa.Column("operator_session_id", sa.String(length=36), nullable=True),
        sa.Column("idempotency_key", sa.String(length=255), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("mode", sa.String(length=32), nullable=False),
        sa.Column("fallback_mode", sa.String(length=32), nullable=False),
        sa.Column("handoff_e164", sa.String(length=20), nullable=True),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("engine_handoff_id", sa.String(length=128), nullable=True),
        sa.Column("media_session_id", sa.String(length=128), nullable=True),
        sa.Column("signaling_url", sa.Text(), nullable=True),
        sa.Column("trace_id", sa.String(length=128), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("claimed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("declined_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("cancelled_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("failure_reason", sa.String(length=255), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["assigned_operator_user_id"], ["users.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["call_id"], ["calls.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["establishment_id"], ["establishments.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["operator_session_id"], ["operator_sessions.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["requested_by_user_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "establishment_id",
            "idempotency_key",
            name="uq_handoff_requests_establishment_idempotency_key",
        ),
    )
    for column in (
        "assigned_operator_user_id",
        "call_id",
        "engine_handoff_id",
        "establishment_id",
        "expires_at",
        "idempotency_key",
        "media_session_id",
        "status",
    ):
        op.create_index(f"ix_handoff_requests_{column}", "handoff_requests", [column])

    op.create_table(
        "whatsapp_call_permissions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("establishment_id", sa.String(length=36), nullable=False),
        sa.Column("phone_e164", sa.String(length=20), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("provider", sa.String(length=32), nullable=False),
        sa.Column("source", sa.String(length=64), nullable=False),
        sa.Column("provider_request_id", sa.String(length=128), nullable=True),
        sa.Column("requested_by_user_id", sa.String(length=36), nullable=True),
        sa.Column("requested_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("granted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revocation_reason", sa.String(length=255), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["establishment_id"], ["establishments.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["requested_by_user_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "establishment_id",
            "phone_e164",
            name="uq_whatsapp_permissions_establishment_phone",
        ),
    )
    op.create_index(
        "ix_whatsapp_call_permissions_establishment_id",
        "whatsapp_call_permissions",
        ["establishment_id"],
    )
    op.create_index(
        "ix_whatsapp_call_permissions_phone_e164",
        "whatsapp_call_permissions",
        ["phone_e164"],
    )
    op.create_index(
        "ix_whatsapp_call_permissions_status",
        "whatsapp_call_permissions",
        ["status"],
    )

    op.add_column(
        "campaign_enrollments",
        sa.Column("locked_until", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "campaign_enrollments",
        sa.Column("lease_owner", sa.String(length=64), nullable=True),
    )
    op.add_column(
        "campaign_enrollments",
        sa.Column("max_attempts", sa.Integer(), nullable=False, server_default="3"),
    )
    op.add_column(
        "campaign_enrollments",
        sa.Column("last_error", sa.String(length=255), nullable=True),
    )
    bind = op.get_bind()
    if bind.dialect.name == "sqlite":
        with op.batch_alter_table("campaign_enrollments") as batch_op:
            batch_op.create_unique_constraint(
                "uq_campaign_enrollments_campaign_lead",
                ["campaign_id", "lead_id"],
            )
    else:
        op.create_unique_constraint(
            "uq_campaign_enrollments_campaign_lead",
            "campaign_enrollments",
            ["campaign_id", "lead_id"],
        )
    op.create_index("ix_campaign_enrollments_locked_until", "campaign_enrollments", ["locked_until"])
    op.create_index("ix_campaign_enrollments_lease_owner", "campaign_enrollments", ["lease_owner"])


def downgrade() -> None:
    op.drop_index("ix_campaign_enrollments_lease_owner", table_name="campaign_enrollments")
    op.drop_index("ix_campaign_enrollments_locked_until", table_name="campaign_enrollments")
    bind = op.get_bind()
    if bind.dialect.name == "sqlite":
        with op.batch_alter_table("campaign_enrollments") as batch_op:
            batch_op.drop_constraint(
                "uq_campaign_enrollments_campaign_lead",
                type_="unique",
            )
    else:
        op.drop_constraint(
            "uq_campaign_enrollments_campaign_lead",
            "campaign_enrollments",
            type_="unique",
        )
    op.drop_column("campaign_enrollments", "last_error")
    op.drop_column("campaign_enrollments", "max_attempts")
    op.drop_column("campaign_enrollments", "lease_owner")
    op.drop_column("campaign_enrollments", "locked_until")
    op.drop_index("ix_whatsapp_call_permissions_status", table_name="whatsapp_call_permissions")
    op.drop_index("ix_whatsapp_call_permissions_phone_e164", table_name="whatsapp_call_permissions")
    op.drop_index("ix_whatsapp_call_permissions_establishment_id", table_name="whatsapp_call_permissions")
    op.drop_table("whatsapp_call_permissions")
    for column in (
        "status",
        "media_session_id",
        "idempotency_key",
        "expires_at",
        "establishment_id",
        "engine_handoff_id",
        "call_id",
        "assigned_operator_user_id",
    ):
        op.drop_index(f"ix_handoff_requests_{column}", table_name="handoff_requests")
    op.drop_table("handoff_requests")
    op.drop_index("ix_operator_sessions_user_id", table_name="operator_sessions")
    op.drop_index("ix_operator_sessions_status", table_name="operator_sessions")
    op.drop_index("ix_operator_sessions_establishment_id", table_name="operator_sessions")
    op.drop_table("operator_sessions")
    op.drop_column("campaigns", "from_e164")
    op.drop_column("campaigns", "profile_id")
    op.drop_column("campaigns", "channel")
    op.drop_column("campaigns", "provider")

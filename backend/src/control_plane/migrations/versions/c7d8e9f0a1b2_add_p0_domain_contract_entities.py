# ruff: noqa
"""add p0 domain contract entities

Revision ID: c7d8e9f0a1b2
Revises: c4d5e6f7a8b9
Create Date: 2026-08-24 23:20:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import control_plane.db.models.base


revision: str = "c7d8e9f0a1b2"
down_revision: Union[str, None] = "c4d5e6f7a8b9"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _dialect_name() -> str:
    return op.get_context().dialect.name


def upgrade() -> None:
    dialect_name = _dialect_name()
    if dialect_name == "postgresql":
        with op.get_context().autocommit_block():
            op.execute("ALTER TYPE call_provider ADD VALUE IF NOT EXISTS 'meta'")
            op.execute("ALTER TYPE call_provider ADD VALUE IF NOT EXISTS 'fake'")
            op.execute("ALTER TYPE phone_provider ADD VALUE IF NOT EXISTS 'meta'")
            op.execute("ALTER TYPE phone_provider ADD VALUE IF NOT EXISTS 'fake'")

    op.add_column(
        "calls",
        sa.Column("channel", sa.String(length=32), nullable=False, server_default="pstn"),
    )
    if dialect_name == "postgresql":
        op.execute(
            "UPDATE calls SET channel = 'whatsapp', provider = 'meta' "
            "WHERE provider::text = 'whatsapp'"
        )
    else:
        op.execute(
            "UPDATE calls SET channel = 'whatsapp', provider = 'meta' "
            "WHERE provider = 'whatsapp'"
        )
    op.create_index("ix_calls_channel", "calls", ["channel"])

    op.add_column(
        "phone_numbers",
        sa.Column("channel", sa.String(length=32), nullable=False, server_default="pstn"),
    )
    if dialect_name == "postgresql":
        op.execute(
            "UPDATE phone_numbers SET channel = 'whatsapp', provider = 'meta' "
            "WHERE provider::text = 'whatsapp'"
        )
    else:
        op.execute(
            "UPDATE phone_numbers SET channel = 'whatsapp', provider = 'meta' "
            "WHERE provider = 'whatsapp'"
        )

    op.add_column("call_tool_logs", sa.Column("invocation_id", sa.String(length=128), nullable=True))
    op.add_column("call_tool_logs", sa.Column("trace_id", sa.String(length=128), nullable=True))
    op.add_column("call_tool_logs", sa.Column("schema_hash", sa.String(length=128), nullable=True))
    op.add_column(
        "call_tool_logs",
        sa.Column("outcome", sa.String(length=32), nullable=False, server_default="success"),
    )
    op.create_index("ix_call_tool_logs_invocation_id", "call_tool_logs", ["invocation_id"])
    op.create_index("ix_call_tool_logs_trace_id", "call_tool_logs", ["trace_id"])
    op.create_index("ix_call_tool_logs_outcome", "call_tool_logs", ["outcome"])

    op.add_column("handoff_requests", sa.Column("lease_owner", sa.String(length=64), nullable=True))
    op.add_column("handoff_requests", sa.Column("locked_until", sa.DateTime(timezone=True), nullable=True))
    op.create_index("ix_handoff_requests_lease_owner", "handoff_requests", ["lease_owner"])
    op.create_index("ix_handoff_requests_locked_until", "handoff_requests", ["locked_until"])

    if dialect_name == "sqlite":
        with op.batch_alter_table("whatsapp_call_permissions") as batch_op:
            batch_op.drop_constraint("uq_whatsapp_permissions_establishment_phone", type_="unique")
            batch_op.create_unique_constraint(
                "uq_whatsapp_permissions_establishment_phone_provider",
                ["establishment_id", "phone_e164", "provider"],
            )
    else:
        op.drop_constraint(
            "uq_whatsapp_permissions_establishment_phone",
            "whatsapp_call_permissions",
            type_="unique",
        )
        op.create_unique_constraint(
            "uq_whatsapp_permissions_establishment_phone_provider",
            "whatsapp_call_permissions",
            ["establishment_id", "phone_e164", "provider"],
        )

    op.create_table(
        "establishment_crm_bindings",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("establishment_id", sa.String(length=36), nullable=False),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column("external_account_id", sa.String(length=128), nullable=False),
        sa.Column("display_name", sa.String(length=255), nullable=True),
        sa.Column("selection_source", sa.String(length=64), nullable=False, server_default="manual"),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("routes", control_plane.db.models.base.JSONB(), nullable=True),
        sa.Column("defaults", control_plane.db.models.base.JSONB(), nullable=True),
        sa.Column("metadata_json", control_plane.db.models.base.JSONB(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.ForeignKeyConstraint(["establishment_id"], ["establishments.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "establishment_id",
            "provider",
            "external_account_id",
            name="uq_establishment_crm_bindings_est_provider_account",
        ),
    )
    op.create_index("ix_establishment_crm_bindings_establishment_id", "establishment_crm_bindings", ["establishment_id"])
    op.create_index("ix_establishment_crm_bindings_is_active", "establishment_crm_bindings", ["is_active"])

    op.create_table(
        "api_keys",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("establishment_id", sa.String(length=36), nullable=False),
        sa.Column("created_by_user_id", sa.String(length=36), nullable=True),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("key_prefix", sa.String(length=16), nullable=False),
        sa.Column("key_hash", sa.String(length=128), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="active"),
        sa.Column("rate_limit_per_minute", sa.Integer(), nullable=False, server_default="60"),
        sa.Column("scopes", control_plane.db.models.base.JSONB(), nullable=True),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.ForeignKeyConstraint(["created_by_user_id"], ["users.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["establishment_id"], ["establishments.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("key_hash", name="uq_api_keys_key_hash"),
    )
    op.create_index("ix_api_keys_establishment_id", "api_keys", ["establishment_id"])
    op.create_index("ix_api_keys_key_prefix", "api_keys", ["key_prefix"])
    op.create_index("ix_api_keys_status", "api_keys", ["status"])

    op.create_table(
        "campaign_attempts",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("campaign_id", sa.String(length=36), nullable=False),
        sa.Column("enrollment_id", sa.String(length=36), nullable=False),
        sa.Column("lead_id", sa.String(length=36), nullable=False),
        sa.Column("call_id", sa.String(length=36), nullable=True),
        sa.Column("attempt_number", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="leased"),
        sa.Column("provider", sa.String(length=32), nullable=False, server_default="twilio"),
        sa.Column("channel", sa.String(length=32), nullable=False, server_default="pstn"),
        sa.Column("from_e164", sa.String(length=20), nullable=True),
        sa.Column("to_e164", sa.String(length=20), nullable=False),
        sa.Column("lease_owner", sa.String(length=64), nullable=True),
        sa.Column("locked_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("next_attempt_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("idempotency_key", sa.String(length=255), nullable=False),
        sa.Column("last_error", sa.String(length=255), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.ForeignKeyConstraint(["call_id"], ["calls.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["campaign_id"], ["campaigns.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["enrollment_id"], ["campaign_enrollments.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["lead_id"], ["leads.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "campaign_id",
            "enrollment_id",
            "attempt_number",
            name="uq_campaign_attempts_campaign_enrollment_attempt",
        ),
        sa.UniqueConstraint(
            "campaign_id",
            "idempotency_key",
            name="uq_campaign_attempts_campaign_idempotency_key",
        ),
    )
    for column in (
        "campaign_id",
        "enrollment_id",
        "lead_id",
        "lease_owner",
        "locked_until",
        "next_attempt_at",
        "status",
    ):
        op.create_index(f"ix_campaign_attempts_{column}", "campaign_attempts", [column])


def downgrade() -> None:
    for column in (
        "status",
        "next_attempt_at",
        "locked_until",
        "lease_owner",
        "lead_id",
        "enrollment_id",
        "campaign_id",
    ):
        op.drop_index(f"ix_campaign_attempts_{column}", table_name="campaign_attempts")
    op.drop_table("campaign_attempts")
    op.drop_index("ix_api_keys_status", table_name="api_keys")
    op.drop_index("ix_api_keys_key_prefix", table_name="api_keys")
    op.drop_index("ix_api_keys_establishment_id", table_name="api_keys")
    op.drop_table("api_keys")
    op.drop_index("ix_establishment_crm_bindings_is_active", table_name="establishment_crm_bindings")
    op.drop_index("ix_establishment_crm_bindings_establishment_id", table_name="establishment_crm_bindings")
    op.drop_table("establishment_crm_bindings")

    if _dialect_name() == "sqlite":
        with op.batch_alter_table("whatsapp_call_permissions") as batch_op:
            batch_op.drop_constraint(
                "uq_whatsapp_permissions_establishment_phone_provider",
                type_="unique",
            )
            batch_op.create_unique_constraint(
                "uq_whatsapp_permissions_establishment_phone",
                ["establishment_id", "phone_e164"],
            )
    else:
        op.drop_constraint(
            "uq_whatsapp_permissions_establishment_phone_provider",
            "whatsapp_call_permissions",
            type_="unique",
        )
        op.create_unique_constraint(
            "uq_whatsapp_permissions_establishment_phone",
            "whatsapp_call_permissions",
            ["establishment_id", "phone_e164"],
        )

    op.drop_index("ix_handoff_requests_locked_until", table_name="handoff_requests")
    op.drop_index("ix_handoff_requests_lease_owner", table_name="handoff_requests")
    op.drop_column("handoff_requests", "locked_until")
    op.drop_column("handoff_requests", "lease_owner")
    op.drop_index("ix_call_tool_logs_outcome", table_name="call_tool_logs")
    op.drop_index("ix_call_tool_logs_trace_id", table_name="call_tool_logs")
    op.drop_index("ix_call_tool_logs_invocation_id", table_name="call_tool_logs")
    op.drop_column("call_tool_logs", "outcome")
    op.drop_column("call_tool_logs", "schema_hash")
    op.drop_column("call_tool_logs", "trace_id")
    op.drop_column("call_tool_logs", "invocation_id")
    op.drop_column("phone_numbers", "channel")
    op.drop_index("ix_calls_channel", table_name="calls")
    op.drop_column("calls", "channel")

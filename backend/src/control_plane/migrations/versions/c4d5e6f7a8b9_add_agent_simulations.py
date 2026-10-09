# ruff: noqa
"""add agent simulations

Revision ID: c4d5e6f7a8b9
Revises: b3c4d5e6f7a8
Create Date: 2026-08-24 23:20:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import control_plane.db.models.base


revision: str = "c4d5e6f7a8b9"
down_revision: Union[str, None] = "b3c4d5e6f7a8"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "agent_simulations",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("establishment_id", sa.String(length=36), nullable=False),
        sa.Column("agent_id", sa.String(length=36), nullable=False),
        sa.Column("agent_version_id", sa.String(length=36), nullable=False),
        sa.Column("call_id", sa.String(length=36), nullable=False),
        sa.Column("created_by_user_id", sa.String(length=36), nullable=True),
        sa.Column("engine_simulation_id", sa.String(length=128), nullable=True),
        sa.Column("voice_media_session_id", sa.String(length=128), nullable=True),
        sa.Column("voice_signaling_url", sa.Text(), nullable=True),
        sa.Column("provider_mode", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("prompt_snapshot", sa.Text(), nullable=False),
        sa.Column("model_config_snapshot", control_plane.db.models.base.JSONB(), nullable=False),
        sa.Column("tools_config_snapshot", control_plane.db.models.base.JSONB(), nullable=False),
        sa.Column("metadata_json", control_plane.db.models.base.JSONB(), nullable=True),
        sa.Column("last_turn_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["agent_id"], ["agents.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["agent_version_id"], ["agent_versions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["call_id"], ["calls.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["created_by_user_id"], ["users.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["establishment_id"], ["establishments.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("call_id", name="uq_agent_simulations_call_id"),
    )
    op.create_index("ix_agent_simulations_agent_id", "agent_simulations", ["agent_id"])
    op.create_index(
        "ix_agent_simulations_agent_version_id",
        "agent_simulations",
        ["agent_version_id"],
    )
    op.create_index(
        "ix_agent_simulations_engine_simulation_id",
        "agent_simulations",
        ["engine_simulation_id"],
    )
    op.create_index(
        "ix_agent_simulations_voice_media_session_id",
        "agent_simulations",
        ["voice_media_session_id"],
    )
    op.create_index(
        "ix_agent_simulations_establishment_id",
        "agent_simulations",
        ["establishment_id"],
    )
    op.create_index("ix_agent_simulations_status", "agent_simulations", ["status"])

    op.create_table(
        "agent_simulation_turns",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("simulation_id", sa.String(length=36), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("input_text", sa.Text(), nullable=False),
        sa.Column("response_text", sa.Text(), nullable=False),
        sa.Column("tool_results", control_plane.db.models.base.JSONB(), nullable=True),
        sa.Column("engine_turn_id", sa.String(length=128), nullable=True),
        sa.Column("trace_id", sa.String(length=128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["simulation_id"], ["agent_simulations.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_agent_simulation_turns_engine_turn_id",
        "agent_simulation_turns",
        ["engine_turn_id"],
    )
    op.create_index(
        "ix_agent_simulation_turns_simulation_id",
        "agent_simulation_turns",
        ["simulation_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_agent_simulation_turns_simulation_id", table_name="agent_simulation_turns")
    op.drop_index("ix_agent_simulation_turns_engine_turn_id", table_name="agent_simulation_turns")
    op.drop_table("agent_simulation_turns")
    op.drop_index("ix_agent_simulations_status", table_name="agent_simulations")
    op.drop_index("ix_agent_simulations_establishment_id", table_name="agent_simulations")
    op.drop_index("ix_agent_simulations_voice_media_session_id", table_name="agent_simulations")
    op.drop_index("ix_agent_simulations_engine_simulation_id", table_name="agent_simulations")
    op.drop_index("ix_agent_simulations_agent_version_id", table_name="agent_simulations")
    op.drop_index("ix_agent_simulations_agent_id", table_name="agent_simulations")
    op.drop_table("agent_simulations")

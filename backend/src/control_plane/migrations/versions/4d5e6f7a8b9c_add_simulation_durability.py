# ruff: noqa
"""add simulation durability fields

Revision ID: 4d5e6f7a8b9c
Revises: 3c4d5e6f7a8b
Create Date: 2026-09-07 21:10:00.000000

"""

from typing import Sequence, Union

from alembic import context, op
import sqlalchemy as sa
import control_plane.db.models.base


revision: str = "4d5e6f7a8b9c"
down_revision: Union[str, None] = "3c4d5e6f7a8b"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("agent_simulations") as batch_op:
        batch_op.add_column(sa.Column("client_request_key_hash", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("request_hash", sa.String(length=64), nullable=True))
        batch_op.add_column(
            sa.Column("operation_status", sa.String(length=32), nullable=False, server_default="succeeded")
        )
        batch_op.add_column(sa.Column("failure_code", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("owner_token", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("deadline_at", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(sa.Column("dispatch_started_at", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(
            sa.Column("execution_state", sa.String(length=32), nullable=False, server_default="legacy")
        )
        batch_op.add_column(
            sa.Column("next_turn_sequence", sa.Integer(), nullable=False, server_default="1")
        )
        batch_op.add_column(sa.Column("active_turn_id", sa.String(length=36), nullable=True))
        batch_op.add_column(
            sa.Column("voice_used", sa.Boolean(), nullable=False, server_default=sa.false())
        )
    op.create_index(
        op.f("ix_agent_simulations_client_request_key_hash"),
        "agent_simulations",
        ["client_request_key_hash"],
    )

    with op.batch_alter_table("agent_simulation_turns") as batch_op:
        batch_op.alter_column("response_text", existing_type=sa.Text(), nullable=True)
        batch_op.add_column(sa.Column("created_by_user_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("client_turn_key_hash", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("request_hash", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("sequence", sa.Integer(), nullable=True))
        batch_op.add_column(
            sa.Column("operation_status", sa.String(length=32), nullable=False, server_default="succeeded")
        )
        batch_op.add_column(sa.Column("failure_code", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("owner_token", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("deadline_at", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(sa.Column("dispatch_started_at", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(
            sa.Column("tool_manifest", control_plane.db.models.base.JSONB(), nullable=True)
        )
        batch_op.create_foreign_key(
            "fk_agent_simulation_turns_created_by_user_id_users",
            "users",
            ["created_by_user_id"],
            ["id"],
            ondelete="SET NULL",
        )
    op.create_index(
        op.f("ix_agent_simulation_turns_client_turn_key_hash"),
        "agent_simulation_turns",
        ["client_turn_key_hash"],
    )

    op.execute(
        """
        with ordered_turns as (
            select
                t.id,
                s.created_by_user_id,
                row_number() over (
                    partition by t.simulation_id
                    order by t.created_at, t.id
                ) as turn_sequence
            from agent_simulation_turns t
            join agent_simulations s on s.id = t.simulation_id
        )
        update agent_simulation_turns
        set
            created_by_user_id = ordered_turns.created_by_user_id,
            sequence = ordered_turns.turn_sequence
        from ordered_turns
        where agent_simulation_turns.id = ordered_turns.id
        """
    )
    op.execute(
        """
        update agent_simulations
        set
            operation_status = 'succeeded',
            execution_state = 'legacy',
            next_turn_sequence = coalesce((
                select max(sequence) + 1
                from agent_simulation_turns
                where agent_simulation_turns.simulation_id = agent_simulations.id
            ), 1),
            voice_used = false
        """
    )

    with op.batch_alter_table("agent_simulations") as batch_op:
        batch_op.create_check_constraint(
            "ck_agent_simulations_operation_status",
            "operation_status in ('pending', 'succeeded', 'failed', 'uncertain')",
        )
        batch_op.create_check_constraint(
            "ck_agent_simulations_execution_state",
            "execution_state in ('ready', 'blocked', 'unavailable', 'legacy')",
        )
        batch_op.create_check_constraint(
            "ck_agent_simulations_nonlegacy_fence",
            "execution_state = 'legacy' or (client_request_key_hash is not null and request_hash is not null and owner_token is not null and deadline_at is not null)",
        )
        batch_op.create_unique_constraint(
            "uq_agent_simulations_replay_key",
            ["establishment_id", "created_by_user_id", "agent_id", "client_request_key_hash"],
        )

    with op.batch_alter_table("agent_simulation_turns") as batch_op:
        batch_op.alter_column("sequence", existing_type=sa.Integer(), nullable=False)
        batch_op.create_check_constraint(
            "ck_agent_simulation_turns_operation_status",
            "operation_status in ('pending', 'succeeded', 'failed', 'uncertain')",
        )
        batch_op.create_check_constraint(
            "ck_agent_simulation_turns_key_fence",
            "client_turn_key_hash is null or (request_hash is not null and owner_token is not null and deadline_at is not null)",
        )
        batch_op.create_unique_constraint(
            "uq_agent_simulation_turns_replay_key",
            ["simulation_id", "created_by_user_id", "client_turn_key_hash"],
        )
        batch_op.create_unique_constraint(
            "uq_agent_simulation_turns_sequence",
            ["simulation_id", "sequence"],
        )


def _require_legacy_only_downgrade() -> None:
    """Do not erase replay evidence or invent text for uncertain responses."""
    predicate = """
        EXISTS (
            SELECT 1 FROM agent_simulations
            WHERE execution_state <> 'legacy' OR client_request_key_hash IS NOT NULL
        ) OR EXISTS (
            SELECT 1 FROM agent_simulation_turns
            WHERE client_turn_key_hash IS NOT NULL OR response_text IS NULL
        )
    """
    message = "simulation durability downgrade requires a pre-durability snapshot; recovery records must be preserved"
    if op.get_bind().dialect.name == "postgresql":
        op.execute("LOCK TABLE agent_simulations, agent_simulation_turns IN ACCESS EXCLUSIVE MODE")
        # Offline SQL must retain the same guard, before executing any DROP.
        op.execute(sa.text(f"DO $$ BEGIN IF {predicate} THEN RAISE EXCEPTION '{message}'; END IF; END $$;"))
    elif context.is_offline_mode():
        raise RuntimeError("SQLite downgrade requires an online recovery-record check")
    else:
        # A zero-row write starts SQLite's driver transaction and obtains a
        # write reservation, preventing an insert between the check and DDL.
        op.execute("UPDATE agent_simulations SET id = id WHERE 0 = 1")
        if op.get_bind().scalar(sa.text(f"SELECT CASE WHEN {predicate} THEN 1 ELSE 0 END")):
            raise RuntimeError(message)


def downgrade() -> None:
    _require_legacy_only_downgrade()
    op.drop_index(op.f("ix_agent_simulation_turns_client_turn_key_hash"), table_name="agent_simulation_turns")
    with op.batch_alter_table("agent_simulation_turns") as batch_op:
        batch_op.drop_constraint("uq_agent_simulation_turns_sequence", type_="unique")
        batch_op.drop_constraint("uq_agent_simulation_turns_replay_key", type_="unique")
        batch_op.drop_constraint("ck_agent_simulation_turns_key_fence", type_="check")
        batch_op.drop_constraint("ck_agent_simulation_turns_operation_status", type_="check")
        batch_op.drop_constraint("fk_agent_simulation_turns_created_by_user_id_users", type_="foreignkey")
        batch_op.drop_column("tool_manifest")
        batch_op.drop_column("finished_at")
        batch_op.drop_column("dispatch_started_at")
        batch_op.drop_column("deadline_at")
        batch_op.drop_column("owner_token")
        batch_op.drop_column("failure_code")
        batch_op.drop_column("operation_status")
        batch_op.drop_column("sequence")
        batch_op.drop_column("request_hash")
        batch_op.drop_column("client_turn_key_hash")
        batch_op.drop_column("created_by_user_id")
        batch_op.alter_column("response_text", existing_type=sa.Text(), nullable=False)

    op.drop_index(op.f("ix_agent_simulations_client_request_key_hash"), table_name="agent_simulations")
    with op.batch_alter_table("agent_simulations") as batch_op:
        batch_op.drop_constraint("uq_agent_simulations_replay_key", type_="unique")
        batch_op.drop_constraint("ck_agent_simulations_nonlegacy_fence", type_="check")
        batch_op.drop_constraint("ck_agent_simulations_execution_state", type_="check")
        batch_op.drop_constraint("ck_agent_simulations_operation_status", type_="check")
        batch_op.drop_column("voice_used")
        batch_op.drop_column("active_turn_id")
        batch_op.drop_column("next_turn_sequence")
        batch_op.drop_column("execution_state")
        batch_op.drop_column("finished_at")
        batch_op.drop_column("dispatch_started_at")
        batch_op.drop_column("deadline_at")
        batch_op.drop_column("owner_token")
        batch_op.drop_column("failure_code")
        batch_op.drop_column("operation_status")
        batch_op.drop_column("request_hash")
        batch_op.drop_column("client_request_key_hash")

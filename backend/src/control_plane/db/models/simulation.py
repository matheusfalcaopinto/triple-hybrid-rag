"""Agent simulation models."""

from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from control_plane.db.models.base import JSONB, Base, TimestampMixin


class AgentSimulation(Base, TimestampMixin):
    """Pinned agent-version simulation session."""

    __tablename__ = "agent_simulations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    establishment_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("establishments.id", ondelete="CASCADE"), nullable=False, index=True
    )
    agent_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("agents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    agent_version_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("agent_versions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    call_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("calls.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    created_by_user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    engine_simulation_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    voice_media_session_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    voice_signaling_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    provider_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="fake")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="active", index=True)
    prompt_snapshot: Mapped[str] = mapped_column(Text, nullable=False)
    model_config_snapshot: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    tools_config_snapshot: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    last_turn_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    client_request_key_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    request_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    operation_status: Mapped[str] = mapped_column(String(32), nullable=False, default="succeeded")
    failure_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    owner_token: Mapped[str | None] = mapped_column(String(36), nullable=True)
    deadline_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    dispatch_started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    execution_state: Mapped[str] = mapped_column(String(32), nullable=False, default="legacy")
    next_turn_sequence: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    active_turn_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    voice_used: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    __table_args__ = (
        CheckConstraint(
            "operation_status in ('pending', 'succeeded', 'failed', 'uncertain')",
            name="ck_agent_simulations_operation_status",
        ),
        CheckConstraint(
            "execution_state in ('ready', 'blocked', 'unavailable', 'legacy')",
            name="ck_agent_simulations_execution_state",
        ),
        CheckConstraint(
            "execution_state = 'legacy' or (client_request_key_hash is not null and request_hash is not null and owner_token is not null and deadline_at is not null)",
            name="ck_agent_simulations_nonlegacy_fence",
        ),
        UniqueConstraint(
            "establishment_id",
            "created_by_user_id",
            "agent_id",
            "client_request_key_hash",
            name="uq_agent_simulations_replay_key",
        ),
    )


class AgentSimulationTurn(Base, TimestampMixin):
    """Text turn exchanged inside a simulation session."""

    __tablename__ = "agent_simulation_turns"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    simulation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("agent_simulations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    input_text: Mapped[str] = mapped_column(Text, nullable=False)
    response_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    tool_results: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB, nullable=True)
    engine_turn_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    trace_id: Mapped[str] = mapped_column(String(128), nullable=False)
    created_by_user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    client_turn_key_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    request_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    sequence: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    operation_status: Mapped[str] = mapped_column(String(32), nullable=False, default="succeeded")
    failure_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    owner_token: Mapped[str | None] = mapped_column(String(36), nullable=True)
    deadline_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    dispatch_started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    tool_manifest: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB, nullable=True)

    __table_args__ = (
        CheckConstraint(
            "operation_status in ('pending', 'succeeded', 'failed', 'uncertain')",
            name="ck_agent_simulation_turns_operation_status",
        ),
        CheckConstraint(
            "client_turn_key_hash is null or (request_hash is not null and owner_token is not null and deadline_at is not null)",
            name="ck_agent_simulation_turns_key_fence",
        ),
        UniqueConstraint(
            "simulation_id",
            "created_by_user_id",
            "client_turn_key_hash",
            name="uq_agent_simulation_turns_replay_key",
        ),
        UniqueConstraint(
            "simulation_id",
            "sequence",
            name="uq_agent_simulation_turns_sequence",
        ),
    )

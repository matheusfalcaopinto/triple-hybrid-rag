"""CLI adapter for tenant-scoped dashboard feedback submissions."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from typing import Any, TextIO

import asyncpg

from triple_hybrid_rag.cli_workflows import _close_pool, _loads_mapping
from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.feedback import (
    DashboardFeedbackRepository,
    FeedbackSubmission,
    FeedbackValidationError,
    validate_feedback_submission,
)


def register_feedback_commands(subparsers: argparse._SubParsersAction[Any]) -> None:
    feedback = subparsers.add_parser(
        "feedback",
        help="Submit tenant-scoped dashboard feedback to the canonical feedback table",
    )
    feedback_sub = feedback.add_subparsers(dest="feedback_command", required=True)
    submit = feedback_sub.add_parser("submit", help="Persist one feedback record")
    submit.add_argument("--tenant", required=True)
    submit.add_argument("--subject", required=True)
    submit.add_argument("--trace-id", default=None)
    submit.add_argument("--target-kind", default="answer")
    submit.add_argument("--target-id", default=None)
    submit.add_argument("--rating", type=float, default=None)
    submit.add_argument("--outcome", default=None)
    submit.add_argument("--tag", action="append", default=None)
    submit.add_argument("--comment", default="")
    submit.add_argument("--metadata-json", default="{}")
    submit.add_argument("--feedback-id", default=None)
    submit.add_argument("--json", action="store_true")


def run_feedback_command(
    args: argparse.Namespace | Sequence[str] | None = None,
    *,
    output_stream: TextIO | None = None,
) -> int:
    stream = output_stream or sys.stdout
    namespace = _parse_args(args)
    try:
        payload = asyncio.run(_run_payload(namespace))
        exit_code = 0 if payload.get("status") == "ok" else 1
    except FeedbackValidationError as exc:
        payload = {"command": _command(namespace), "status": "invalid", "error": str(exc)}
        exit_code = 2
    except ValueError as exc:
        payload = {"command": _command(namespace), "status": "invalid", "error": str(exc)}
        exit_code = 2
    except Exception as exc:  # pragma: no cover - defensive CLI boundary.
        payload = {
            "command": _command(namespace),
            "status": "error",
            "error_type": type(exc).__name__,
        }
        exit_code = 1
    print(json.dumps(payload, default=str, indent=2), file=stream)
    return exit_code


async def _run_payload(args: argparse.Namespace) -> dict[str, Any]:
    if args.feedback_command != "submit":
        raise FeedbackValidationError(f"unknown feedback command: {args.feedback_command}")
    submission = _submission_from_args(args)
    validate_feedback_submission(
        submission, tenant_id=args.tenant, subject=args.subject, feedback_id=args.feedback_id
    )
    config = get_settings()
    pool = await _create_content_pool(config, tenant_id=args.tenant)
    try:
        repository = DashboardFeedbackRepository(pool)
        record = await repository.submit(
            submission,
            tenant_id=args.tenant,
            subject=args.subject,
            feedback_id=args.feedback_id,
        )
    finally:
        await _close_pool(pool)
    feedback = record.to_public_dict()
    status = "ok" if feedback["persistence"].get("status") == "persisted" else "error"
    payload = {"command": _command(args), "status": status, "feedback": feedback}
    if status != "ok":
        payload["reason"] = "feedback_persistence_unavailable"
    return payload


async def _create_content_pool(config: RAGConfig, *, tenant_id: str) -> Any:
    database_url = str(getattr(config, "database_url", "") or "").strip()
    if not database_url:
        raise ValueError("content database is not configured")
    from triple_hybrid_rag.tenant import TenantScopedPool

    pool = await asyncpg.create_pool(database_url, min_size=1, max_size=2)
    return TenantScopedPool(pool, tenant_id)


def _submission_from_args(args: argparse.Namespace) -> FeedbackSubmission:
    metadata = _loads_mapping(args.metadata_json, field="metadata_json")
    return FeedbackSubmission(
        trace_id=args.trace_id,
        target_kind=args.target_kind,
        target_id=args.target_id,
        rating=args.rating,
        outcome=args.outcome,
        tags=tuple(args.tag or ()),
        comment=args.comment,
        metadata=dict(metadata),
    )


def _parse_args(args: argparse.Namespace | Sequence[str] | None) -> argparse.Namespace:
    if isinstance(args, argparse.Namespace):
        return args
    parser = argparse.ArgumentParser(prog="thr feedback")
    subparsers = parser.add_subparsers(dest="command", required=True)
    register_feedback_commands(subparsers)
    argv = list(args or sys.argv[1:])
    if argv and argv[0] == "feedback":
        return parser.parse_args(argv)
    return parser.parse_args(["feedback", *argv])


def _command(args: argparse.Namespace) -> str:
    return f"feedback {getattr(args, 'feedback_command', '')}".strip()


def main(argv: Sequence[str] | None = None) -> int:
    return run_feedback_command(argv)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["main", "register_feedback_commands", "run_feedback_command"]

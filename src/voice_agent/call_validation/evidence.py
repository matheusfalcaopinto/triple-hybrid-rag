"""Private synthetic-call receipts; general runtime logs keep their redaction policy."""

from __future__ import annotations

from contextlib import closing
from dataclasses import asdict
from typing import Any

from .scope import CallTestScope
from .store import ScopeError, SuiteStore


class CallSuiteEvidence:
    def __init__(
        self, scope: CallTestScope, session_id: str, participant_phone: str,
    ) -> None:
        self.scope = scope
        self.session_id = session_id
        self._participant_phone = participant_phone
        self.context: Any = None

    def record(self, kind: str, payload: dict[str, Any]) -> None:
        with closing(SuiteStore(self.scope.run_dir)) as store:
            try:
                current_case = store.current_case(self.scope.call_sid)["case_id"]
            except ScopeError:
                # The greeting can run before the operator selects a case.
                # An unassigned receipt cannot approve a manual case.
                current_case = None
            store.record_evidence(
                kind,
                self._redact({
                    "run_id": self.scope.run_id,
                    "binding_id": self.scope.binding_id,
                    "session_id": self.session_id,
                    **payload,
                }),
                call_sid=self.scope.call_sid,
                case_id=current_case,
            )

    def on_continuation(self, receipt: Any) -> None:
        payload = asdict(receipt)
        if self.context is not None and receipt.event in {
            "user_context_updated", "tool_context_updated", "generation_requested",
        }:
            payload["context_messages"] = list(self.context.messages)
        self.record("continuation", payload)
        if receipt.event == "user_context_updated":
            # Only a context update after the armed invocation can open this
            # barrier. The store verifies case/tool consumption and stage.
            with closing(SuiteStore(self.scope.run_dir)) as store:
                store.release_input_barriers(self.scope, receipt.context_revision)

    def _redact(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: self._redact(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._redact(item) for item in value]
        if isinstance(value, str) and self._participant_phone:
            phone = self._participant_phone
            value = value.replace(phone, "<participant-phone>")
            digits = "".join(char for char in phone if char.isdigit())
            if len(digits) >= 8:
                value = value.replace(digits, "<participant-phone>")
        return value

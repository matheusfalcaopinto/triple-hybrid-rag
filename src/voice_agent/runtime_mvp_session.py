from __future__ import annotations

from typing import final, override

from .processors.call_continuation import CallContinuationCoordinator
from .processors.runtime_frames import CallScope, OutputEpoch, TurnState
from .runtime_profiles import ProfilePreparationError, RuntimeProfile
from .transports.observed_twilio_state import TwilioPlaybackObserver
from .transports.playback_ledger import PlaybackEvidenceLedger
from .transports.validated_twilio_serializer import PlaybackMarkHook


@final
class RuntimeMvpSession:
    def __init__(self, profile: RuntimeProfile, scope: CallScope) -> None:
        if profile.profile_id != "mvp-core":
            raise ProfilePreparationError(profile.profile_id, "observed session requires mvp-core")
        self.profile = profile
        self.scope = scope
        self.turn_state = TurnState(self.scope)
        self.ledger = PlaybackEvidenceLedger(self.turn_state.epoch)
        self.observer = TwilioPlaybackObserver(
            self.ledger, self.turn_state.epoch, scope.stream,
        )
        self.coordinator: MvpCallContinuationCoordinator | None = None
        self.active = True

    def mark_hook(self) -> PlaybackMarkHook:
        return PlaybackMarkHook(
            self.ledger, self.observer.resolve_mark, self.observer.on_receipt,
        )

    def close(self) -> None:
        if not self.active:
            return
        self.active = False
        self.observer.reject_output()
        _ = self.ledger.activate_epoch(OutputEpoch(self.ledger.snapshot().epoch + 1))
        if self.coordinator is not None:
            self.coordinator.close()
            self.coordinator = None


@final
class MvpCallContinuationCoordinator(CallContinuationCoordinator):
    def __init__(
        self, session: RuntimeMvpSession, session_id: str, *, ambiguous_ack_guard: bool,
    ) -> None:
        super().__init__(
            call_id=session.scope.call, session_id=session_id,
            ambiguous_ack_guard=ambiguous_ack_guard,
        )
        self.mvp_session: RuntimeMvpSession | None = session
        session.coordinator = self

    @override
    def close(self) -> None:
        super().close()
        self.mvp_session = None

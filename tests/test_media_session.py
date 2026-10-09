import pytest

from voice_agent.media_session import (
    MediaSessionBinding,
    MediaSessionProtocolError,
    bind_twilio_call_data,
    bind_twilio_start_event,
    validate_twilio_stream_event,
)


def test_bind_twilio_call_data_requires_stream_and_call_sid() -> None:
    binding = bind_twilio_call_data(
        {"stream_id": "MZ123", "call_id": "CA123"},
        expected_call_sid="CA123",
    )

    assert binding == MediaSessionBinding(stream_sid="MZ123", call_sid="CA123")


def test_bind_twilio_call_data_rejects_mismatched_call_sid() -> None:
    with pytest.raises(MediaSessionProtocolError):
        bind_twilio_call_data(
            {"stream_id": "MZ123", "call_id": "CAactual"},
            expected_call_sid="CArequested",
        )


def test_bind_twilio_start_event_accepts_raw_twilio_start() -> None:
    binding = bind_twilio_start_event(
        {
            "event": "start",
            "streamSid": "MZ123",
            "start": {"callSid": "CA123"},
        }
    )

    assert binding.stream_sid == "MZ123"
    assert binding.call_sid == "CA123"


@pytest.mark.parametrize("event", ["media", "dtmf", "mark", "stop"])
def test_validate_twilio_stream_event_accepts_bound_stream(event: str) -> None:
    binding = MediaSessionBinding(stream_sid="MZ123", call_sid="CA123")
    message = {"event": event, "streamSid": "MZ123"}

    assert validate_twilio_stream_event(message, binding) == event


def test_validate_twilio_stream_event_rejects_wrong_stream() -> None:
    binding = MediaSessionBinding(stream_sid="MZ123", call_sid="CA123")

    with pytest.raises(MediaSessionProtocolError):
        validate_twilio_stream_event(
            {"event": "dtmf", "streamSid": "MZ999", "dtmf": {"digit": "1"}},
            binding,
        )


def test_validate_twilio_stream_event_rejects_unexpected_event() -> None:
    binding = MediaSessionBinding(stream_sid="MZ123", call_sid="CA123")

    with pytest.raises(MediaSessionProtocolError):
        validate_twilio_stream_event({"event": "clear", "streamSid": "MZ123"}, binding)

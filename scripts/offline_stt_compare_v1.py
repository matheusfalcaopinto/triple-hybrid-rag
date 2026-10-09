#!/usr/bin/env python3
"""Prepare and optionally run offline STT comparison for the V1 diagnostic call.

Default execution is local and offline: it cuts caller-only PCM into WAV
segments, extracts the live Cartesia baseline from call logs, and writes a
PII-safe report. Use ``--run`` only after the local ai-local STT server is
validated. Use ``--cartesia-batch`` only when an external Cartesia batch
baseline for the exact same WAV cuts is explicitly wanted.
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import dataclasses
import datetime as dt
import json
import os
import re
import shutil
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Sequence

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CALL_SID = "CAe1876902c7c345f8481b1460df1dee3c"
DEFAULT_RUN_DIR = REPO_ROOT / "data/call-validation/rodada-v1-diagnostica-20260923"
DEFAULT_INPUT_DIR = DEFAULT_RUN_DIR / "stt-input"
DEFAULT_OUTPUT_DIR = DEFAULT_RUN_DIR / "offline-stt-comparison"
DEFAULT_LOG_PATH = REPO_ROOT / f"logs/calls/{DEFAULT_CALL_SID}.jsonl"
SAMPLE_RATE = 8000
CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2
BYTES_PER_SECOND = SAMPLE_RATE * CHANNELS * SAMPLE_WIDTH_BYTES
LOCAL_MODELS = ("stt_whisper", "stt_nemotron")
LOCAL_MODEL_LANGUAGE = {
    "stt_whisper": "pt",
    "stt_nemotron": "pt-BR",
}
CARTESIA_BATCH_MODEL = "ink-whisper"
CARTESIA_BATCH_LANGUAGE = "pt"
CARTESIA_BATCH_URL = "https://api.cartesia.ai/stt"
CARTESIA_VERSION = "2025-04-16"


@dataclasses.dataclass(frozen=True)
class FrameIndex:
    time_ns: list[int]
    offset_bytes: list[int]
    lengths: list[int]

    @property
    def total_bytes(self) -> int:
        if not self.offset_bytes:
            return 0
        return self.offset_bytes[-1] + self.lengths[-1]


@dataclasses.dataclass(frozen=True)
class VadWindow:
    turn_id: int
    start_time_ns: int
    stop_time_ns: int


@dataclasses.dataclass(frozen=True)
class Transcript:
    turn_id: int
    text: str
    monotonic_ns: int
    source: str
    language: str | None


@dataclasses.dataclass(frozen=True)
class SegmentPlan:
    segment_id: str
    turn_id: int
    label: str
    expected_kind: str
    expected_summary: str
    notes: str
    start_time_ns: int
    stop_time_ns: int
    start_offset: int
    stop_offset: int
    cartesia_live_text: str
    cartesia_live_source: str
    cartesia_live_language: str | None

    @property
    def duration_ms(self) -> float:
        return (self.stop_offset - self.start_offset) / BYTES_PER_SECOND * 1000


GROUND_TRUTH_BY_TURN: dict[int, tuple[str, str, str, str]] = {
    2: (
        "v1_1_name_fragment",
        "presentation_fragment",
        "User starts presentation and naming instruction.",
        "First fragment was split by live STT.",
    ),
    4: (
        "v1_1_treatment_fragment",
        "presentation_fragment",
        "User gives treatment preference and conversational mode.",
        "Contains the phrase live STT treated as a name.",
    ),
    6: (
        "v1_2_request_test_sheet",
        "block_request",
        "User asks to read the test sheet.",
        "Live STT split this request in two final texts.",
    ),
    8: (
        "v1_2_block_a",
        "block_selector",
        "User selects block A.",
        "",
    ),
    10: (
        "v1_3_block_b",
        "block_selector",
        "User asks for block B.",
        "One extra short live STT final may belong to spillover/noise.",
    ),
    12: (
        "v1_4_block_c",
        "block_selector",
        "User asks for block C.",
        "",
    ),
    14: (
        "v1_5_trip_prompt",
        "task_prompt",
        "User asks for three points about organizing a trip.",
        "",
    ),
    16: (
        "v1_5_stop_command",
        "barge_in_command",
        "User says the stop command.",
        "Live STT rendered the command as a different short final.",
    ),
    18: (
        "v1_5_music_topic",
        "topic_change",
        "User changes the topic to music.",
        "",
    ),
    20: (
        "v1_6_music_more",
        "task_prompt",
        "User asks for more about music.",
        "",
    ),
    22: (
        "v1_6_backchannel_1",
        "backchannel",
        "User says a short backchannel.",
        "No live Cartesia final text was emitted for this VAD window.",
    ),
    24: (
        "v1_6_backchannel_2",
        "backchannel",
        "User says a short backchannel.",
        "",
    ),
    26: (
        "v1_6_backchannel_3",
        "backchannel",
        "User says a short backchannel.",
        "",
    ),
    28: (
        "v1_7_closing",
        "closing",
        "User closes the call.",
        "",
    ),
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSONL row") from exc
    return rows


def _load_frame_index(path: Path) -> FrameIndex:
    frames = _read_jsonl(path)
    if not frames:
        raise ValueError(f"{path} has no frame rows")
    return FrameIndex(
        time_ns=[int(row.get("wall_time_ns") or row["monotonic_ns"]) for row in frames],
        offset_bytes=[int(row["offset_bytes"]) for row in frames],
        lengths=[int(row["length_bytes"]) for row in frames],
    )


def _timestamp_to_ns(value: str) -> int:
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    return int(parsed.timestamp() * 1_000_000_000)


def _event_time_ns(row: dict[str, Any]) -> int:
    timestamp = row.get("timestamp")
    if isinstance(timestamp, str) and timestamp:
        return _timestamp_to_ns(timestamp)
    return int(row["monotonic_ns"])


def _extract_events(path: Path) -> tuple[list[VadWindow], list[Transcript], dict[str, Any]]:
    events = _read_jsonl(path)
    started_by_turn: dict[int, int] = {}
    vad_windows: list[VadWindow] = []
    transcripts: list[Transcript] = []
    call_meta: dict[str, Any] = {}
    for row in events:
        event = row.get("event")
        turn_id = row.get("turn_id")
        if row.get("call_sid"):
            call_meta["call_sid"] = row["call_sid"]
        if row.get("timestamp") and "first_timestamp" not in call_meta:
            call_meta["first_timestamp"] = row["timestamp"]
        if row.get("timestamp"):
            call_meta["last_timestamp"] = row["timestamp"]
        if event == "vad_user_started" and isinstance(turn_id, int):
            started_by_turn[turn_id] = _event_time_ns(row)
        elif event == "vad_user_stopped" and isinstance(turn_id, int):
            start = started_by_turn.get(turn_id)
            if start is None:
                continue
            vad_windows.append(
                VadWindow(
                    turn_id=turn_id,
                    start_time_ns=start,
                    stop_time_ns=_event_time_ns(row),
                )
            )
        elif event == "user_transcription_final" and isinstance(turn_id, int):
            transcripts.append(
                Transcript(
                    turn_id=turn_id,
                    text=str(row.get("text") or ""),
                    monotonic_ns=int(row["monotonic_ns"]),
                    source=str(row.get("source") or ""),
                    language=row.get("language"),
                )
            )
    return vad_windows, transcripts, call_meta


def _offset_for_time(frame_index: FrameIndex, time_ns: int, *, side: str) -> int:
    if side == "left":
        index = bisect.bisect_left(frame_index.time_ns, time_ns)
    elif side == "right":
        index = bisect.bisect_right(frame_index.time_ns, time_ns) - 1
    else:
        raise ValueError(f"unknown side: {side}")
    index = min(max(index, 0), len(frame_index.offset_bytes) - 1)
    if side == "right":
        return frame_index.offset_bytes[index] + frame_index.lengths[index]
    return frame_index.offset_bytes[index]


def _safe_segment_id(label: str, turn_id: int) -> str:
    cleaned = re.sub(r"[^a-z0-9_]+", "_", label.lower()).strip("_")
    return f"{turn_id:02d}_{cleaned}"


def _build_segment_plan(
    *,
    frame_index: FrameIndex,
    vad_windows: Sequence[VadWindow],
    transcripts: Sequence[Transcript],
    pre_pad_ms: int,
    post_pad_ms: int,
) -> list[SegmentPlan]:
    transcripts_by_turn: dict[int, list[Transcript]] = {}
    for item in transcripts:
        transcripts_by_turn.setdefault(item.turn_id, []).append(item)

    plans: list[SegmentPlan] = []
    sorted_windows = sorted(vad_windows, key=lambda item: item.start_time_ns)
    next_start_by_turn = {
        window.turn_id: next_window.start_time_ns
        for window, next_window in zip(sorted_windows, sorted_windows[1:], strict=False)
    }
    for window in sorted_windows:
        label, expected_kind, expected_summary, notes = GROUND_TRUTH_BY_TURN.get(
            window.turn_id,
            (f"turn_{window.turn_id}", "unknown", "Unmapped V1 caller segment.", ""),
        )
        start_ns = window.start_time_ns - pre_pad_ms * 1_000_000
        stop_ns = window.stop_time_ns + post_pad_ms * 1_000_000
        next_start_ns = next_start_by_turn.get(window.turn_id)
        if next_start_ns is not None:
            next_segment_start_ns = next_start_ns - pre_pad_ms * 1_000_000
            if stop_ns > next_segment_start_ns > start_ns:
                stop_ns = next_segment_start_ns
        start_offset = _offset_for_time(frame_index, start_ns, side="left")
        stop_offset = _offset_for_time(frame_index, stop_ns, side="right")
        start_offset = min(max(start_offset, 0), frame_index.total_bytes)
        stop_offset = min(max(stop_offset, start_offset), frame_index.total_bytes)
        live_items = transcripts_by_turn.get(window.turn_id, [])
        plans.append(
            SegmentPlan(
                segment_id=_safe_segment_id(label, window.turn_id),
                turn_id=window.turn_id,
                label=label,
                expected_kind=expected_kind,
                expected_summary=expected_summary,
                notes=notes,
                start_time_ns=start_ns,
                stop_time_ns=stop_ns,
                start_offset=start_offset,
                stop_offset=stop_offset,
                cartesia_live_text=" ".join(item.text.strip() for item in live_items).strip(),
                cartesia_live_source=", ".join(
                    sorted({item.source for item in live_items if item.source})
                ),
                cartesia_live_language=next(
                    (item.language for item in live_items if item.language),
                    None,
                ),
            )
        )
    return plans


def _write_wav_segment(
    *,
    pcm_path: Path,
    destination: Path,
    start_offset: int,
    stop_offset: int,
) -> None:
    with pcm_path.open("rb") as source:
        source.seek(start_offset)
        data = source.read(stop_offset - start_offset)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(destination), "wb") as wav:
        wav.setnchannels(CHANNELS)
        wav.setsampwidth(SAMPLE_WIDTH_BYTES)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(data)


def _normalise_response_text(payload: Any) -> str:
    if isinstance(payload, dict):
        for key in ("text", "transcript", "transcription"):
            value = payload.get(key)
            if isinstance(value, str):
                return value
        if isinstance(payload.get("data"), dict):
            return _normalise_response_text(payload["data"])
    if isinstance(payload, str):
        return payload
    return ""


def _masked_text_state(text: str) -> str:
    cleaned = " ".join(text.split())
    if not cleaned:
        return "empty"
    return f"present:{len(cleaned)} chars"


def _display_path(path: Path) -> str:
    with contextlib.suppress(ValueError):
        return str(path.relative_to(REPO_ROOT))
    return str(path)


def _write_manifest(
    *,
    output_dir: Path,
    call_meta: dict[str, Any],
    pcm_path: Path,
    timeline_path: Path,
    log_path: Path,
    segments: Sequence[SegmentPlan],
    local_results: dict[str, Any] | None = None,
    cartesia_batch_results: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest = {
        "schema_version": 1,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "mode": "offline_stt_compare_v1",
        "source": {
            "call_sid": call_meta.get("call_sid"),
            "first_timestamp": call_meta.get("first_timestamp"),
            "last_timestamp": call_meta.get("last_timestamp"),
            "pcm_path": _display_path(pcm_path),
            "timeline_path": _display_path(timeline_path),
            "log_path": _display_path(log_path),
            "encoding": "pcm_s16le",
            "sample_rate": SAMPLE_RATE,
            "channels": CHANNELS,
            "cartesia_live_baseline": "logs/calls user_transcription_final events",
            "ground_truth": "V1 diagnostic human script/attempt notes; not provider output",
        },
        "segments": [
            {
                "segment_id": segment.segment_id,
                "turn_id": segment.turn_id,
                "label": segment.label,
                "expected_kind": segment.expected_kind,
                "expected_summary": segment.expected_summary,
                "notes": segment.notes,
                "audio_path": f"segments/{segment.segment_id}.wav",
                "start_offset": segment.start_offset,
                "stop_offset": segment.stop_offset,
                "duration_ms": round(segment.duration_ms, 3),
                "cartesia_live": {
                    "text": segment.cartesia_live_text,
                    "source": segment.cartesia_live_source,
                    "language": segment.cartesia_live_language,
                },
            }
            for segment in segments
        ],
        "local_results": local_results or {},
        "cartesia_batch_results": cartesia_batch_results or {},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def _collect_existing_results(raw_dir: Path) -> dict[str, Any]:
    results: dict[str, Any] = {}
    if not raw_dir.exists():
        return results
    for result_path in sorted(raw_dir.glob("*/*.json")):
        model = result_path.parent.name
        segment_id = result_path.stem
        with result_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        results.setdefault(model, {})[segment_id] = {
            "raw_path": str(result_path.relative_to(raw_dir.parent)),
            "text": _normalise_response_text(payload),
            "ok": "error" not in payload,
        }
    return results


def _write_report(
    *,
    output_dir: Path,
    segments: Sequence[SegmentPlan],
    local_results: dict[str, Any],
    cartesia_batch_results: dict[str, Any],
    include_pii: bool = False,
) -> None:
    lines: list[str] = [
        "# Offline STT comparison V1",
        "",
        "This report is PII-safe by default. Raw provider texts stay in `manifest.json` "
        "and `raw/` under the ignored data directory.",
        "",
        "## Sources",
        "",
        "- Live Cartesia baseline: `user_transcription_final` events from the call log.",
        "- Ground truth: V1 diagnostic script/attempt notes, kept as intent summaries.",
        "- Local models: only populated after `--run`.",
        "- Cartesia batch: only populated after `--cartesia-batch`.",
        "",
        "## Segments",
        "",
        "| Segment | Intent | Duration ms | Live Cartesia | Local results | "
        "Cartesia batch | Notes |",
        "| --- | --- | ---: | --- | --- | --- | --- |",
    ]
    for segment in segments:
        local_state = []
        for model in LOCAL_MODELS:
            payload = (local_results.get(model) or {}).get(segment.segment_id) or {}
            local_state.append(f"{model}:{_masked_text_state(str(payload.get('text') or ''))}")
        batch_payload = (cartesia_batch_results.get(CARTESIA_BATCH_MODEL) or {}).get(
            segment.segment_id
        ) or {}
        if include_pii:
            live = segment.cartesia_live_text.replace("|", "\\|") or "empty"
        else:
            live = _masked_text_state(segment.cartesia_live_text)
        notes = segment.notes.replace("|", "\\|") if segment.notes else ""
        lines.append(
            "| "
            + " | ".join(
                [
                    segment.segment_id,
                    segment.expected_kind,
                    f"{segment.duration_ms:.1f}",
                    live,
                    "<br>".join(local_state),
                    _masked_text_state(str(batch_payload.get("text") or "")),
                    notes,
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Use",
            "",
            "Prepare only:",
            "",
            "```bash",
            "python3 scripts/offline_stt_compare_v1.py",
            "```",
            "",
            "Run local ai-local STT after the server is validated:",
            "",
            "```bash",
            "python3 scripts/offline_stt_compare_v1.py --run --server-url http://127.0.0.1:8000",
            "```",
            "",
            "Run same-cut Cartesia batch baseline on the prepared clips:",
            "",
            "```bash",
            "python3 scripts/offline_stt_compare_v1.py --cartesia-batch",
            "```",
            "",
        ]
    )
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def _prepare_segments(args: argparse.Namespace) -> tuple[list[SegmentPlan], dict[str, Any]]:
    pcm_path = args.pcm_path
    timeline_path = args.timeline_path
    log_path = args.log_path
    output_dir = args.output_dir

    if args.clean and output_dir.exists():
        shutil.rmtree(output_dir)

    frame_index = _load_frame_index(timeline_path)
    vad_windows, transcripts, call_meta = _extract_events(log_path)
    segments = _build_segment_plan(
        frame_index=frame_index,
        vad_windows=vad_windows,
        transcripts=transcripts,
        pre_pad_ms=args.pre_pad_ms,
        post_pad_ms=args.post_pad_ms,
    )
    if not segments:
        raise RuntimeError("No VAD segments found; cannot build comparison audio")

    for segment in segments:
        _write_wav_segment(
            pcm_path=pcm_path,
            destination=output_dir / "segments" / f"{segment.segment_id}.wav",
            start_offset=segment.start_offset,
            stop_offset=segment.stop_offset,
        )

    local_results = _collect_existing_results(output_dir / "raw/local")
    cartesia_batch_results = _collect_existing_results(output_dir / "raw/cartesia")
    manifest = _write_manifest(
        output_dir=output_dir,
        call_meta=call_meta,
        pcm_path=pcm_path,
        timeline_path=timeline_path,
        log_path=log_path,
        segments=segments,
        local_results=local_results,
        cartesia_batch_results=cartesia_batch_results,
    )
    _write_report(
        output_dir=output_dir,
        segments=segments,
        local_results=local_results,
        cartesia_batch_results=cartesia_batch_results,
        include_pii=args.include_pii_report,
    )
    return segments, manifest


def _post_local_transcription(
    *,
    server_url: str,
    audio_path: Path,
    model: str,
    language: str,
    timeout: int,
) -> dict[str, Any]:
    endpoint = server_url.rstrip("/") + "/v1/audio/transcriptions"
    with audio_path.open("rb") as handle:
        started = time.monotonic()
        response = requests.post(
            endpoint,
            data={"model": model, "language": language},
            files={"file": (audio_path.name, handle, "audio/wav")},
            timeout=timeout,
        )
        elapsed_ms = (time.monotonic() - started) * 1000
    payload: dict[str, Any]
    try:
        payload = dict(response.json())
    except ValueError:
        payload = {"text": response.text}
    payload["_http_status"] = response.status_code
    payload["_elapsed_ms"] = round(elapsed_ms, 3)
    if response.status_code >= 400:
        payload.setdefault("error", f"HTTP {response.status_code}")
    return payload


def _run_local_stt(args: argparse.Namespace, segments: Sequence[SegmentPlan]) -> None:
    raw_root = args.output_dir / "raw/local"
    for model in LOCAL_MODELS:
        model_dir = raw_root / model
        model_dir.mkdir(parents=True, exist_ok=True)
        language = LOCAL_MODEL_LANGUAGE[model]
        for segment in segments:
            audio_path = args.output_dir / "segments" / f"{segment.segment_id}.wav"
            payload = _post_local_transcription(
                server_url=args.server_url,
                audio_path=audio_path,
                model=model,
                language=language,
                timeout=args.timeout,
            )
            (model_dir / f"{segment.segment_id}.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )


def _load_env_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def _cartesia_client() -> Any | None:
    try:
        from cartesia import Cartesia  # type: ignore
    except ImportError:
        return None
    api_key = os.environ.get("CARTESIA_API_KEY")
    if not api_key:
        raise RuntimeError("CARTESIA_API_KEY is not set")
    return Cartesia(api_key=api_key)


def _ensure_cartesia_key(args: argparse.Namespace) -> str:
    if args.cartesia_env:
        _load_env_file(args.cartesia_env)
    if not os.environ.get("CARTESIA_API_KEY"):
        for candidate in (REPO_ROOT / ".env", REPO_ROOT.parent / "hermes-call-engine/.env"):
            if candidate.exists():
                _load_env_file(candidate)
            if os.environ.get("CARTESIA_API_KEY"):
                break
    api_key = (os.environ.get("CARTESIA_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("CARTESIA_API_KEY is not set")
    return api_key


def _run_cartesia_batch_http(*, api_key: str, audio_path: Path, timeout: int) -> dict[str, Any]:
    with audio_path.open("rb") as handle:
        started = time.monotonic()
        response = requests.post(
            CARTESIA_BATCH_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Cartesia-Version": CARTESIA_VERSION,
                "X-Cartesia-Version": CARTESIA_VERSION,
            },
            data={
                "model": CARTESIA_BATCH_MODEL,
                "language": CARTESIA_BATCH_LANGUAGE,
            },
            files={"file": (audio_path.name, handle, "audio/wav")},
            timeout=timeout,
        )
        elapsed_ms = (time.monotonic() - started) * 1000
    try:
        payload = dict(response.json())
    except ValueError:
        payload = {"text": response.text}
    payload["_http_status"] = response.status_code
    payload["_elapsed_ms"] = round(elapsed_ms, 3)
    if response.status_code >= 400:
        payload.setdefault("error", f"HTTP {response.status_code}")
    return payload


def _run_cartesia_batch(args: argparse.Namespace, segments: Sequence[SegmentPlan]) -> None:
    api_key = _ensure_cartesia_key(args)
    client = _cartesia_client()
    raw_root = args.output_dir / "raw/cartesia" / CARTESIA_BATCH_MODEL
    raw_root.mkdir(parents=True, exist_ok=True)
    for segment in segments:
        audio_path = args.output_dir / "segments" / f"{segment.segment_id}.wav"
        if client is None:
            payload = _run_cartesia_batch_http(
                api_key=api_key,
                audio_path=audio_path,
                timeout=args.timeout,
            )
        else:
            with audio_path.open("rb") as handle:
                started = time.monotonic()
                result = client.stt.transcribe(
                    file=handle,
                    model=CARTESIA_BATCH_MODEL,
                    language=CARTESIA_BATCH_LANGUAGE,
                )
                elapsed_ms = (time.monotonic() - started) * 1000
            if hasattr(result, "model_dump"):
                payload = result.model_dump()
            elif isinstance(result, dict):
                payload = result
            else:
                payload = {"text": str(result)}
            payload["_elapsed_ms"] = round(elapsed_ms, 3)
        (raw_root / f"{segment.segment_id}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def _self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="offline-stt-v1-") as tmp:
        root = Path(tmp)
        pcm = root / "input.pcm"
        timeline = root / "frames.jsonl"
        log = root / "call.jsonl"
        out = root / "out"

        # 3 seconds of deterministic non-silent PCM.
        pcm.write_bytes(bytes((index % 251 for index in range(BYTES_PER_SECOND * 3))))
        frame_rows = []
        for frame in range(150):
            frame_rows.append(
                {
                    "frame": frame,
                    "monotonic_ns": 1_000_000_000 + frame * 20_000_000,
                    "offset_bytes": frame * 320,
                    "length_bytes": 320,
                }
            )
        timeline.write_text(
            "".join(json.dumps(row) + "\n" for row in frame_rows),
            encoding="utf-8",
        )
        log_rows = [
            {
                "event": "call_events_opened",
                "timestamp": "2026-01-01T00:00:00+00:00",
                "call_sid": "CAself",
            },
            {"event": "vad_user_started", "turn_id": 2, "monotonic_ns": 1_200_000_000},
            {"event": "vad_user_stopped", "turn_id": 2, "monotonic_ns": 1_600_000_000},
            {
                "event": "user_transcription_final",
                "turn_id": 2,
                "monotonic_ns": 1_700_000_000,
                "text": " Sensitive Name",
                "source": "CartesiaSTTService#0",
                "language": "pt",
            },
            {"event": "vad_user_started", "turn_id": 22, "monotonic_ns": 2_000_000_000},
            {"event": "vad_user_stopped", "turn_id": 22, "monotonic_ns": 2_180_000_000},
        ]
        log.write_text("".join(json.dumps(row) + "\n" for row in log_rows), encoding="utf-8")
        args = argparse.Namespace(
            pcm_path=pcm,
            timeline_path=timeline,
            log_path=log,
            output_dir=out,
            pre_pad_ms=100,
            post_pad_ms=100,
            clean=True,
            include_pii_report=False,
        )
        segments, manifest = _prepare_segments(args)
        assert len(segments) == 2, segments
        assert segments[0].cartesia_live_text == "Sensitive Name"
        assert segments[1].cartesia_live_text == ""
        with wave.open(str(out / "segments" / f"{segments[0].segment_id}.wav"), "rb") as wav:
            assert wav.getframerate() == SAMPLE_RATE
            assert wav.getnchannels() == CHANNELS
            assert wav.getnframes() > 0
        report_text = (out / "report.md").read_text(encoding="utf-8")
        assert "Sensitive Name" not in report_text
        assert manifest["segments"][0]["cartesia_live"]["text"] == "Sensitive Name"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare and optionally run V1 offline STT comparison segments"
    )
    parser.add_argument(
        "--call-sid",
        default=DEFAULT_CALL_SID,
        help="Call SID used to resolve default input paths",
    )
    parser.add_argument(
        "--pcm-path",
        type=Path,
        default=DEFAULT_INPUT_DIR / f"{DEFAULT_CALL_SID}.pcm",
        help="Caller-only PCM S16LE 8 kHz mono input",
    )
    parser.add_argument(
        "--timeline-path",
        type=Path,
        default=DEFAULT_INPUT_DIR / f"{DEFAULT_CALL_SID}.frames.jsonl",
        help="Frame timeline JSONL for the caller-only PCM",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=DEFAULT_LOG_PATH,
        help="Call event JSONL containing VAD and live Cartesia STT events",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Ignored data output directory for WAV cuts, manifest, raw responses, and report",
    )
    parser.add_argument("--pre-pad-ms", type=int, default=600)
    parser.add_argument("--post-pad-ms", type=int, default=500)
    parser.add_argument("--clean", action="store_true", help="Remove output dir before preparing")
    parser.add_argument(
        "--include-pii-report",
        action="store_true",
        help="Include raw live Cartesia text in report.md; default keeps report PII-safe",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Call local ai-local /v1/audio/transcriptions for each segment and local model",
    )
    parser.add_argument("--server-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument(
        "--cartesia-batch",
        action="store_true",
        help="Call Cartesia SDK ink-whisper for each same-cut WAV segment",
    )
    parser.add_argument(
        "--cartesia-env",
        type=Path,
        help="Optional dotenv file to load CARTESIA_API_KEY from without printing it",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run synthetic fixture checks and exit",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.self_test:
        _self_test()
        print("self-test ok")
        return 0

    if args.call_sid != DEFAULT_CALL_SID:
        default_pcm = DEFAULT_INPUT_DIR / f"{DEFAULT_CALL_SID}.pcm"
        default_timeline = DEFAULT_INPUT_DIR / f"{DEFAULT_CALL_SID}.frames.jsonl"
        default_log = DEFAULT_LOG_PATH
        if args.pcm_path == default_pcm:
            args.pcm_path = DEFAULT_INPUT_DIR / f"{args.call_sid}.pcm"
        if args.timeline_path == default_timeline:
            args.timeline_path = DEFAULT_INPUT_DIR / f"{args.call_sid}.frames.jsonl"
        if args.log_path == default_log:
            args.log_path = REPO_ROOT / f"logs/calls/{args.call_sid}.jsonl"

    for required in (args.pcm_path, args.timeline_path, args.log_path):
        if not required.exists():
            raise FileNotFoundError(required)

    segments, _manifest = _prepare_segments(args)
    if args.run:
        _run_local_stt(args, segments)
    if args.cartesia_batch:
        _run_cartesia_batch(args, segments)

    if args.run or args.cartesia_batch:
        # Refresh manifest and PII-safe report with newly written raw outputs.
        _prepare_segments(
            argparse.Namespace(
                **{
                    **vars(args),
                    "clean": False,
                }
            )
        )

    print(f"prepared {len(segments)} V1 segments in {args.output_dir}")
    if not args.run:
        print("local STT inference was not run; pass --run after ai-local is validated")
    if not args.cartesia_batch:
        print("Cartesia same-cut batch baseline was not run; pass --cartesia-batch when ready")
    return 0


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        raise SystemExit(main())
    raise SystemExit(130)

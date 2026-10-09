from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import pytest

from voice_agent.services.fixed_audio import (
    FixedAudioCache,
    FixedAudioEntry,
    FixedAudioHit,
    FixedAudioManifest,
    FixedAudioMiss,
    FixedAudioMissReason,
    FixedVoiceIdentity,
)
from voice_agent.services.fixed_utterances import FIXED_UTTERANCES, FixedUtteranceId

# Test-only synthetic mu-law bytes; they are not qualified provider speech.
SYNTHETIC_AUDIO = b"\x90" * 160 + b"\xff" * 3
CONFIG_SHA = "a" * 64
VOICE = FixedVoiceIdentity("selected-voice", "selected-model", CONFIG_SHA)
MANIFEST_FILE = "audio_assets/runtime-mvp/manifest.json"


def _entries() -> tuple[FixedAudioEntry, FixedAudioEntry, FixedAudioEntry, FixedAudioEntry]:
    entries = tuple(
        FixedAudioEntry(
            id=item.id,
            text_sha256=sha256(item.text.encode("utf-8")).hexdigest(),
            locale="pt-BR",
            voice_id=VOICE.voice_id,
            model_id=VOICE.model_id,
            config_sha256=VOICE.config_sha256,
            codec="mulaw",
            sample_rate=8000,
            channels=1,
            samples=len(SYNTHETIC_AUDIO),
            content_samples=160,
            padding_samples=3,
            file=f"{item.id}.raw",
            sha256=sha256(SYNTHETIC_AUDIO).hexdigest(),
        )
        for item in FIXED_UTTERANCES
    )
    return entries[0], entries[1], entries[2], entries[3]


def _write_fixture(root: Path, entries: tuple[FixedAudioEntry, ...], audio: bytes) -> None:
    asset_dir = root / "audio_assets/runtime-mvp"
    asset_dir.mkdir(parents=True)
    manifest = FixedAudioManifest.model_construct(schema_version=1, entries=entries)
    _ = (asset_dir / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
    for entry in entries:
        if entry.file == f"{entry.id}.raw":
            _ = (asset_dir / entry.file).write_bytes(audio)


def test_approved_catalog_and_validated_cache_hit(tmp_path: Path) -> None:
    entries = _entries()
    _write_fixture(tmp_path, entries, SYNTHETIC_AUDIO)
    reads: list[Path] = []

    def read_asset(path: Path) -> bytes:
        reads.append(path)
        return path.read_bytes()

    cache = FixedAudioCache(tmp_path, MANIFEST_FILE, read_asset=read_asset)
    for item in FIXED_UTTERANCES:
        first = cache.lookup(item.id, VOICE)
        second = cache.lookup(item.id, VOICE)
        assert isinstance(first, FixedAudioHit)
        assert first is second
        assert first.text == item.text
        assert first.audio == SYNTHETIC_AUDIO
        assert (first.sample_rate, first.channels) == (8000, 1)
        assert (first.content_samples, first.padding_samples) == (160, 3)
    assert len(reads) == 4
    assert len(set(reads)) == 4


@pytest.mark.parametrize(
    ("field", "changed", "reason"),
    [
        ("text_sha256", "0" * 64, FixedAudioMissReason.IDENTITY),
        ("voice_id", "other-voice", FixedAudioMissReason.IDENTITY),
        ("model_id", "other-model", FixedAudioMissReason.IDENTITY),
        ("config_sha256", "b" * 64, FixedAudioMissReason.IDENTITY),
        ("sha256", "0" * 64, FixedAudioMissReason.CORRUPT),
        ("sha256", "malformed", FixedAudioMissReason.MANIFEST),
        ("samples", 164, FixedAudioMissReason.MANIFEST),
        ("file", "../../outside.raw", FixedAudioMissReason.PATH),
        ("file", "/tmp/outside.raw", FixedAudioMissReason.PATH),
        ("file", "missing.raw", FixedAudioMissReason.UNAVAILABLE),
    ],
)
def test_stale_corrupt_empty_or_external_asset_uses_typed_miss(
    tmp_path: Path, field: str, changed: str | int, reason: FixedAudioMissReason
) -> None:
    entries = _entries()
    changed_entry = entries[0].model_copy(update={field: changed})
    _write_fixture(tmp_path, (changed_entry, *entries[1:]), SYNTHETIC_AUDIO)
    reads: list[Path] = []

    def read_asset(path: Path) -> bytes:
        reads.append(path)
        return path.read_bytes()

    result = FixedAudioCache(tmp_path, MANIFEST_FILE, read_asset=read_asset).lookup(
        FixedUtteranceId.IDLE_WARNING, VOICE
    )
    assert result == FixedAudioMiss(reason)
    assert len(reads) == (
        1 if reason in (FixedAudioMissReason.CORRUPT, FixedAudioMissReason.UNAVAILABLE) else 0
    )


def test_empty_asset_is_a_miss(tmp_path: Path) -> None:
    _write_fixture(tmp_path, _entries(), b"")
    result = FixedAudioCache(tmp_path, MANIFEST_FILE).lookup(FixedUtteranceId.IDLE_WARNING, VOICE)
    assert result == FixedAudioMiss(FixedAudioMissReason.EMPTY)


def test_truncated_audio_with_valid_manifest_is_corrupt(tmp_path: Path) -> None:
    _write_fixture(tmp_path, _entries(), SYNTHETIC_AUDIO[:-1])
    result = FixedAudioCache(tmp_path, MANIFEST_FILE).lookup(FixedUtteranceId.IDLE_WARNING, VOICE)
    assert result == FixedAudioMiss(FixedAudioMissReason.CORRUPT)


def test_symlink_escape_is_rejected_before_asset_read(tmp_path: Path) -> None:
    entries = _entries()
    changed_entry = entries[0].model_copy(update={"file": "linked/escape.raw"})
    _write_fixture(tmp_path, (changed_entry, *entries[1:]), SYNTHETIC_AUDIO)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (tmp_path / "audio_assets/runtime-mvp/linked").symlink_to(outside, target_is_directory=True)
    reads: list[Path] = []

    def read_asset(path: Path) -> bytes:
        reads.append(path)
        return path.read_bytes()

    result = FixedAudioCache(tmp_path, MANIFEST_FILE, read_asset=read_asset).lookup(
        FixedUtteranceId.IDLE_WARNING, VOICE
    )
    assert result == FixedAudioMiss(FixedAudioMissReason.PATH)
    assert reads == []


def test_manifest_symlink_is_rejected_before_read(tmp_path: Path) -> None:
    outside = tmp_path / "outside.json"
    _ = outside.write_text("{}", encoding="utf-8")
    asset_dir = tmp_path / "audio_assets/runtime-mvp"
    asset_dir.mkdir(parents=True)
    (asset_dir / "manifest.json").symlink_to(outside)
    result = FixedAudioCache(tmp_path, MANIFEST_FILE).lookup(FixedUtteranceId.IDLE_WARNING, VOICE)
    assert result == FixedAudioMiss(FixedAudioMissReason.PATH)


def test_changed_call_voice_or_config_never_borrows_cached_audio(tmp_path: Path) -> None:
    _write_fixture(tmp_path, _entries(), SYNTHETIC_AUDIO)
    cache = FixedAudioCache(tmp_path, MANIFEST_FILE)
    assert isinstance(cache.lookup(FixedUtteranceId.IDLE_WARNING, VOICE), FixedAudioHit)
    for identity in (
        FixedVoiceIdentity("other-voice", VOICE.model_id, CONFIG_SHA),
        FixedVoiceIdentity(VOICE.voice_id, "other-model", CONFIG_SHA),
        FixedVoiceIdentity(VOICE.voice_id, VOICE.model_id, "b" * 64),
    ):
        assert cache.lookup(FixedUtteranceId.IDLE_WARNING, identity) == FixedAudioMiss(
            FixedAudioMissReason.IDENTITY
        )

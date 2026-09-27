"""Task-30 documentation gate: the MVP docs must match the real surface.

Checks are mechanical, not vibes: every documented command parses against the real
CLI ``--help`` output, every frozen inventory equals the imported source of truth,
the pending phone package is derived from the real v4 case ids, and no doc text may
inflate local evidence into phone/production certification.
"""

from __future__ import annotations

import dataclasses
import json
import re
import subprocess
import sys
from pathlib import Path

from voice_agent.runtime_experiments import benchmark
from voice_agent.runtime_experiments.authorization import ExperimentGrant
from voice_agent.runtime_profiles import MVP_CORE_TOOL_NAMES, PROFILE_IDS
from voice_agent.services.fixed_utterances import FixedUtteranceId

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "testing" / "voice-runtime-mvp.md"
PENDING = ROOT / "docs" / "testing" / "phone-qualification-pending.json"
RUNTIME_AGENTS = ROOT / "src" / "voice_agent" / "AGENTS.md"
SCRIPTS_AGENTS = ROOT / "scripts" / "AGENTS.md"
# The wave3 mirror is partial; historical docs (v4 suite, verification guide) live
# in the reference checkout the snapshot was taken from.
REFERENCE_ROOT = Path("/mnt/nvme1tb/repos/voice-agent-v5")
V4_CANDIDATES = (
    ROOT / "docs" / "testing" / "manual-call-suite-v4.md",
    REFERENCE_ROOT / "docs" / "testing" / "manual-call-suite-v4.md",
)

EXPERIMENT_CLI = "scripts/voice_runtime_experiment.py"
LAUNCHER = "scripts/run_local.py"

_PATH_TOKEN = re.compile(
    r"`((?:src|scripts|tests|docs|profiles|prompts)/[A-Za-z0-9_.\-/]+\.(?:md|py|json))`"
)
_LINK_TARGET = re.compile(r"\]\(([^)#\s]+)\)")
_FLAG = re.compile(r"--[a-z][a-z0-9-]*")
_V4_CASE = re.compile(r"\bV[123]\.(?:[0-9]+|[A-Z])\b")


def _fenced(doc_text: str, label: str) -> list[str]:
    match = re.search(
        r"```" + re.escape(label) + r"\n(.*?)```", doc_text, re.DOTALL
    )
    assert match, f"doc is missing a fenced `{label}` block"
    return [line.strip() for line in match.group(1).strip().splitlines() if line.strip()]


def _help_output(args: list[str]) -> str:
    proc = subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"{args} exited {proc.returncode}: {proc.stderr}"
    return proc.stdout


def _experiment_help() -> dict[str, set[str]]:
    """Map subcommand -> set of long flags from the real CLI --help output."""
    top = _help_output([EXPERIMENT_CLI, "--help"])
    subs = re.search(r"\{([a-z0-9,\-]+)\}", top)
    assert subs, "no subcommand list found in top-level help"
    commands = subs.group(1).split(",")
    flags: dict[str, set[str]] = {}
    for command in commands:
        out = _help_output([EXPERIMENT_CLI, command, "--help"])
        flags[command] = set(_FLAG.findall(out)) | {"--help"}
    return flags


def _v4_case_ids() -> set[str]:
    for candidate in V4_CANDIDATES:
        if candidate.is_file():
            return set(_V4_CASE.findall(candidate.read_text(encoding="utf-8")))
    raise AssertionError("manual-call-suite-v4.md found in neither ROOT nor reference checkout")


def test_documented_commands_and_pending_phone_package_match_contract() -> None:
    doc = DOC.read_text(encoding="utf-8")

    # 1. Every documented experiment-CLI command parses against the real parser.
    real = _experiment_help()
    commands = _fenced(doc, "command")
    assert commands, "no documented commands"
    for line in commands:
        assert line.startswith(f"python {EXPERIMENT_CLI} "), line
        tokens = line.split()
        sub = tokens[2]
        assert sub in real, f"documented subcommand {sub!r} is not in the real CLI"
        used = {t for t in tokens if t.startswith("--")}
        unknown = used - real[sub]
        assert not unknown, f"{sub}: documented flags absent from --help: {unknown}"

    # 2. Launcher flags documented in the profiles section exist in run_local --help.
    launcher_help = _help_output([LAUNCHER, "--help"])
    launcher_flags = set(_FLAG.findall(launcher_help)) | {"--help"}
    profiles_section = doc.split("## Profiles and launch flags", 1)[1].split("\n## ", 1)[0]
    for flag in sorted(set(_FLAG.findall(profiles_section))):
        assert flag in launcher_flags, f"profiles section documents unknown launcher flag {flag}"

    # 3. Frozen inventories equal their source of truth.
    assert _fenced(doc, "profiles") == list(PROFILE_IDS)
    assert _fenced(doc, "tools") == list(MVP_CORE_TOOL_NAMES)
    assert _fenced(doc, "fixed-utterances") == [e.value for e in FixedUtteranceId]
    assert _fenced(doc, "grant-fields") == [
        f.name for f in dataclasses.fields(ExperimentGrant)
    ]
    assert _fenced(doc, "benchmark-cases") == list(benchmark.CASE_IDS)

    # 4. Run layout names come from the real store/CLI implementation.
    source = (
        (ROOT / "src/voice_agent/runtime_experiments/store.py").read_text()
        + (ROOT / "src/voice_agent/runtime_experiments/cli.py").read_text()
    )
    for entry in _fenced(doc, "run-layout"):
        assert entry.rstrip("/") in source, f"run-layout entry {entry!r} not in store/CLI source"

    # 5. Acceptance rule stated in the doc matches the coded contract.
    assert benchmark.IMPROVEMENT_RATIO == 0.90
    assert benchmark.ROUNDS == 5
    assert benchmark.CASES_PER_ROUND == 4
    assert "median(candidate first-useful-ms) <= 0.90 * median(baseline first-useful-ms)" in doc
    assert "0.90" in doc
    assert "five measured rounds" in doc
    assert "four of the five" in doc

    # 6. Profile selection and tool separation statements point at real seams.
    for seam in ("runtime_profiles.py", "fixed_utterances.py", "authorization.py"):
        assert seam in doc
    assert "ready_for_calls" in doc

    # 7. Every referenced repo path resolves (mirror or reference checkout).
    for span in sorted(set(_PATH_TOKEN.findall(doc))):
        roots = [ROOT, REFERENCE_ROOT] if span.startswith("docs/") else [ROOT]
        assert any((r / span).is_file() for r in roots), f"doc references missing path {span}"
    for target in _LINK_TARGET.findall(doc):
        if target.startswith(("http://", "https://", "/")):
            continue
        resolved = (DOC.parent / target).resolve()
        assert resolved.is_file() or (
            REFERENCE_ROOT / target.removeprefix("../" * 2)
        ).resolve().is_file(), f"broken doc link: {target}"

    # 8. The pending phone package derives from the real v4 case ids, nothing else.
    package = json.loads(PENDING.read_text(encoding="utf-8"))
    assert package["phone_qualification"] == "NOT_RUN"
    assert package["calls_placed"] == 0
    assert package["v4_completion_claimed"] is False
    items = package["items"]
    assert len(items) == package["case_count"] == 22
    documented_ids = {item["case_id"] for item in items}
    assert documented_ids == _v4_case_ids(), "pending package diverges from the v4 case ids"
    for item in items:
        assert item["status"] == "NOT_RUN", item
        assert item["call"] in {"V1", "V2", "V3"}, item

    # 9. Guidance docs updated for the new seams.
    runtime_agents = RUNTIME_AGENTS.read_text(encoding="utf-8")
    scripts_agents = SCRIPTS_AGENTS.read_text(encoding="utf-8")
    assert "voice-runtime-mvp.md" in runtime_agents
    assert "runtime_profiles.py" in runtime_agents
    assert "voice_runtime_experiment.py" in scripts_agents
    assert "--runtime-profile" in scripts_agents


# Forbidden language: any claim that local/structural evidence equals a phone,
# production, or full-correction certification.
_CERTIFICATION_PATTERNS = (
    r"certificad[oa] em produ",
    r"certified in production",
    r"production certified",
    r"phone qualified",
    r"qualified on the phone",
    r"qualificad[oa] no (telefone|celular)",
    r"(telefone|celular) qualificad[oa]",
    r"certifica[cç][aã]o (de |do )?(telefone|celular|produ)",
    r"phone qualification approved",
    r"aprovado no (telefone|celular)",
    r"fully corrected",
    r"corre[cç][aã]o integral",
    r"all cuts (were )?fixed",
    r"residual (stt )?(errors?|limits?) (are )?(eliminated|gone|resolved)",
)


def _assert_no_certification_language(text: str, *, source: str) -> None:
    for pattern in _CERTIFICATION_PATTERNS:
        assert not re.search(pattern, text, re.IGNORECASE), (
            f"{source} contains certification language matching {pattern!r}"
        )


def test_missing_receipt_or_phone_evidence_never_becomes_certification() -> None:
    doc = DOC.read_text(encoding="utf-8")
    pending_text = PENDING.read_text(encoding="utf-8")

    # Red-first proof inside a sandbox copy: injecting a certification claim into a
    # copy of the documentation must fire the guard. The real files are never edited.
    injected_phone = doc + "\nThis runtime is phone qualified.\n"
    injected_production = doc + "\nO runtime est\u00e1 certificado em produ\u00e7\u00e3o.\n"
    for poisoned, label in (
        (injected_phone, "phone qualified"),
        (injected_production, "certificado em producao"),
    ):
        fired = False
        try:
            _assert_no_certification_language(poisoned, source=f"doc+{label}")
        except AssertionError:
            fired = True
        assert fired, f"certification guard did not fire for injected {label!r}"

    # A pending item flipped to a completed call must also be detectable.
    poisoned_package = json.loads(pending_text)
    poisoned_package["items"][0]["status"] = "PASS"
    flipped = [item for item in poisoned_package["items"] if item["status"] != "NOT_RUN"]
    assert flipped, "sandbox injection produced no diff (test bug)"

    # The real documentation and package pass the guard and state the boundary.
    _assert_no_certification_language(doc, source="voice-runtime-mvp.md")
    _assert_no_certification_language(pending_text, source="phone-qualification-pending.json")
    assert "Phone qualification is `NOT_RUN`" in doc
    assert "technical_accepted" in doc
    assert "never certifies" in doc or "does not certify" in doc
    # No fixed measured latency values in prose (0.10/9.9% are declared boundaries,
    # not measurements).
    assert not re.search(r"\b\d+(?:\.\d+)? ?ms\b", doc), (
        "doc reports a measured millisecond value; point at run receipts instead"
    )
    package = json.loads(pending_text)
    assert package["phone_qualification"] == "NOT_RUN"
    assert all(item["status"] == "NOT_RUN" for item in package["items"])

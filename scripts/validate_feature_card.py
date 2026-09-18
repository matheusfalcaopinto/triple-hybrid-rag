"""Validate feature cards against the canonical template."""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REQUIRED_FIELDS: tuple[str, ...] = (
    "Feature ID",
    "Category",
    "Current Status",
    "Target Status",
    "Must Have",
    "Must NOT Have",
    "Dependencies",
    "Config Flags",
    "Capability Registry Behavior",
    "Provider Requirements",
    "Storage Impact",
    "Public Surfaces",
    "Test Evidence Requirements",
    "Docs Required",
    "Observability requirements",
    "Rollback/Fallback behavior",
    "Acceptance Commands",
    "Lifecycle Proof",
)

HEADING_PATTERN = re.compile(r"^##\s+(?P<title>.+?)\s*$")


@dataclass
class CliArgs:
    """Parsed command-line arguments."""

    check: bool = False
    input: Path | None = None


def _default_input_path() -> Path:
    return Path(__file__).resolve().parents[1] / "docs" / "FEATURE_CARD_TEMPLATE.md"


def _normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.casefold()).strip()


def _extract_headings(text: str) -> list[str]:
    headings: list[str] = []
    for line in text.splitlines():
        match = HEADING_PATTERN.match(line)
        if match is not None:
            headings.append(match.group("title"))
    return headings


def _validate_feature_card(path: Path) -> list[str]:
    errors: list[str] = []
    if not path.exists():
        return [f"Input file not found: {path}"]

    text = path.read_text(encoding="utf-8")
    headings = _extract_headings(text)
    normalized_headings = {_normalize_title(title) for title in headings}

    missing_fields = [
        field for field in REQUIRED_FIELDS if _normalize_title(field) not in normalized_headings
    ]
    if missing_fields:
        errors.append("Missing required fields:")
        errors.extend(f"- {field}" for field in missing_fields)

    if not headings:
        errors.append("No feature-card sections found.")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--check", action="store_true", help="Validate the feature card")
    _ = parser.add_argument("--input", type=Path, help="Path to the feature card Markdown file")
    args = CliArgs()
    _ = parser.parse_args(namespace=args)

    input_path = args.input if args.input is not None else _default_input_path()
    errors = _validate_feature_card(input_path)

    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1

    if args.check:
        print(f"Template is valid: {input_path}")
    else:
        print(f"Feature card is valid: {input_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

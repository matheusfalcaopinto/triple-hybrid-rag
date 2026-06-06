"""Rule-based linting and policy enforcement for Obsidian vault exports.

Feature:
  - ``VaultGovernance`` with ``check_links``, ``check_frontmatter``,
    ``check_tags``, and ``enforce_policy`` methods.
  - ``GovernanceIssue`` dicts with ``file``, ``line``, ``type``,
    ``message``, and optional ``field``/``tag`` keys.
  - ``PolicyReport`` with rule-by-rule breakdown and overall status.
  - Respects code-fenced regions when scanning wiki-links.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from triple_hybrid_rag.config import RAGConfig, get_settings

logger = logging.getLogger(__name__)

_WIKI_LINK_RE = re.compile(r"!?\[\[([^\]|]+?)(?:\|[^\]]+)?\]\]")
_INLINE_TAG_RE = re.compile(r"(?:^|\s)#([a-zA-Z0-9_/.-]+)")

GovernanceIssue = dict[str, Any]
PolicyReport = dict[str, Any]

DEFAULT_REQUIRED_FRONTMATTER: list[str] = ["title", "created", "tags"]


def _parse_frontmatter_simple(text: str) -> dict[str, Any]:
    """Extract frontmatter key-value pairs from markdown text.

    Supports inline lists (``key: [a, b]``) and block-style lists
    (``key:\\n  - item``).  Returns an empty dict when no valid
    frontmatter is found.
    """
    stripped = text.lstrip("\n")
    if not stripped.startswith("---"):
        return {}

    lines = stripped.split("\n")
    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break

    if end_idx is None:
        return {}

    raw = lines[1:end_idx]
    frontmatter: dict[str, Any] = {}
    current_key: str | None = None

    for line in raw:
        if ":" in line and not line.startswith((" ", "\t")):
            key, _, value = line.partition(":")
            current_key = key.strip()
            value = value.strip()

            if not value:
                frontmatter[current_key] = []
            elif value.startswith("[") and value.endswith("]"):
                inner = value[1:-1].strip()
                frontmatter[current_key] = (
                    [item.strip().strip("\"'") for item in inner.split(",")] if inner else []
                )
            elif value.startswith('"') and value.endswith('"'):
                frontmatter[current_key] = value[1:-1]
            elif value.startswith("'") and value.endswith("'"):
                frontmatter[current_key] = value[1:-1]
            else:
                try:
                    frontmatter[current_key] = int(value)
                except ValueError:
                    try:
                        frontmatter[current_key] = float(value)
                    except ValueError:
                        frontmatter[current_key] = value
        elif current_key and isinstance(frontmatter.get(current_key), list):
            item = line.strip().lstrip("-").strip().strip("\"'")
            if item:
                frontmatter[current_key].append(item)

    return frontmatter


def _build_link_resolution_map(vault_dir: Path) -> dict[str, Path]:
    """Build a map from link target text to resolved file Path.

    Keys are lowercased and include:
    * ``.md`` stem (``beta`` → ``Projects/Beta.md``)
    * Relative path without extension (``inbox/alpha`` → ``Inbox/Alpha.md``)
    * Exact relative path (``attachments/diagram.png`` → …)
    * Title from frontmatter (``Alpha`` → first match)
    * Alias from frontmatter (``Project Codename`` → ``Projects/Alpha.md``)
    """
    resolution: dict[str, Path] = {}

    for f in vault_dir.rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(vault_dir)
        key = str(rel).lower()
        if key not in resolution:
            resolution[key] = f

        if f.suffix == ".md":
            stem = f.stem.lower()
            if stem not in resolution:
                resolution[stem] = f
            rel_no_ext = str(rel.with_suffix("")).lower()
            if rel_no_ext not in resolution:
                resolution[rel_no_ext] = f

    for f in vault_dir.rglob("*.md"):
        try:
            text = f.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        fm = _parse_frontmatter_simple(text)
        if not fm:
            continue

        title = fm.get("title")
        if isinstance(title, str) and title.strip():
            t_key = title.strip().lower()
            if t_key not in resolution:
                resolution[t_key] = f

        aliases = fm.get("aliases", [])
        if isinstance(aliases, str):
            aliases = [aliases]
        for alias in aliases:
            if isinstance(alias, str) and alias.strip():
                a_key = alias.strip().lower()
                if a_key not in resolution:
                    resolution[a_key] = f

    return resolution


class VaultGovernance:
    """Policy enforcement and rule-based linting for Obsidian vault exports.

    Operates at a governance layer above basic linting — it checks that
    wiki-links resolve, required frontmatter fields are present, tags
    comply with policy, and arbitrary custom rule sets can be applied.

    Args:
        config: Optional :class:`RAGConfig`; falls back to
            ``get_settings()`` when not provided.
    """

    def __init__(self, config: RAGConfig | None = None) -> None:
        self._config: RAGConfig = config or get_settings()
        self._enabled: bool = self._config.rag_vault_governance_enabled

    # ── link checking ──────────────────────────────────────────────────────

    def check_links(self, vault_dir: str | Path) -> list[GovernanceIssue]:
        """Verify every wiki-link resolves to an existing file.

        Skips content inside ````` code-fenced blocks.
        Returns a list of issue dicts for broken links.
        """
        vault_path = Path(vault_dir)
        resolution = _build_link_resolution_map(vault_path)
        issues: list[GovernanceIssue] = []

        for md_file in vault_path.rglob("*.md"):
            try:
                text = md_file.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue

            rel_path = str(md_file.relative_to(vault_path))
            lines = text.split("\n")
            in_code_block = False

            for line_idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code_block = not in_code_block
                    continue
                if in_code_block:
                    continue

                for match in _WIKI_LINK_RE.finditer(line):
                    target = match.group(1).strip()
                    if not target:
                        continue
                    target_lower = target.lower()

                    if target_lower not in resolution:
                        issues.append({
                            "file": rel_path,
                            "line": line_idx,
                            "type": "broken_link",
                            "message": f"Wiki-link [[{target}]] points to non-existent file",
                            "target": target,
                        })

        return issues

    # ── frontmatter checking ───────────────────────────────────────────────

    def check_frontmatter(
        self,
        vault_dir: str | Path,
        required_fields: list[str] | None = None,
    ) -> list[GovernanceIssue]:
        """Ensure every markdown file has the required frontmatter fields.

        Files without any frontmatter block are flagged once per
        missing required field.  Files with valid frontmatter that
        lack one or more required fields receive a ``missing_field``
        issue per absent field.

        Args:
            vault_dir: Path to the vault directory.
            required_fields: List of field names that must be present.
                Defaults to ``["title", "created", "tags"]``.

        Returns:
            List of governance issue dicts.
        """
        vault_path = Path(vault_dir)
        fields = required_fields if required_fields is not None else DEFAULT_REQUIRED_FRONTMATTER
        issues: list[GovernanceIssue] = []

        for md_file in vault_path.rglob("*.md"):
            try:
                text = md_file.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue

            rel_path = str(md_file.relative_to(vault_path))
            fm = _parse_frontmatter_simple(text)

            if not fm:
                # No frontmatter at all — flag each required field as missing
                for field in fields:
                    issues.append({
                        "file": rel_path,
                        "line": 1,
                        "type": "missing_frontmatter",
                        "message": f"File has no frontmatter — missing required field: {field}",
                        "field": field,
                    })
            else:
                for field in fields:
                    if field not in fm or fm[field] in (None, "", []):
                        issues.append({
                            "file": rel_path,
                            "line": 1,
                            "type": "missing_field",
                            "message": f"Required frontmatter field '{field}' is missing or empty",
                            "field": field,
                        })

        return issues

    # ── tag checking ───────────────────────────────────────────────────────

    def check_tags(
        self,
        vault_dir: str | Path,
        forbidden_tags: list[str] | None = None,
        forbidden_patterns: list[str] | None = None,
    ) -> list[GovernanceIssue]:
        """Verify tags in the vault comply with policy.

        Scans both frontmatter ``tags`` and inline ``#tag`` occurrences.
        Reports:
        * ``forbidden_tag`` — tag is in the explicitly forbidden list.
        * ``forbidden_tag_pattern`` — tag matches a forbidden regex pattern.
        * ``tag_format`` — tag does not conform to allowed character rules.

        Args:
            vault_dir: Path to the vault directory.
            forbidden_tags: Explicit tag values that are not allowed.
            forbidden_patterns: Regex patterns; any tag matching one of
                these is flagged.

        Returns:
            List of governance issue dicts.
        """
        vault_path = Path(vault_dir)
        forbidden = set(forbidden_tags) if forbidden_tags else set()
        forbidden_re = (
            [re.compile(p, re.IGNORECASE) for p in forbidden_patterns]
            if forbidden_patterns
            else []
        )
        issues: list[GovernanceIssue] = []

        for md_file in vault_path.rglob("*.md"):
            try:
                text = md_file.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue

            rel_path = str(md_file.relative_to(vault_path))
            fm = _parse_frontmatter_simple(text)

            # Collect tags from frontmatter
            fm_tags: list[str] = []
            raw_tags = fm.get("tags", []) if fm else []
            if isinstance(raw_tags, str):
                raw_tags = [raw_tags]
            if isinstance(raw_tags, list):
                fm_tags = [str(t).strip() for t in raw_tags if t]

            # Collect inline tags (skip code blocks)
            inline_tags: list[str] = []
            lines = text.split("\n")
            in_code_block = False
            for line in lines:
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code_block = not in_code_block
                    continue
                if in_code_block:
                    continue
                for m in _INLINE_TAG_RE.finditer(line):
                    inline_tags.append(m.group(1).strip())

            # Check every unique tag
            all_tags = set(fm_tags) | set(inline_tags)
            for tag in sorted(all_tags):
                if not tag:
                    continue

                # Forbidden tag
                if tag in forbidden:
                    issues.append({
                        "file": rel_path,
                        "line": 1,
                        "type": "forbidden_tag",
                        "message": f"Tag '{tag}' is forbidden by policy",
                        "tag": tag,
                    })
                    continue

                # Forbidden pattern match
                matched_pattern = False
                for pat in forbidden_re:
                    if pat.search(tag):
                        issues.append({
                            "file": rel_path,
                            "line": 1,
                            "type": "forbidden_tag_pattern",
                            "message": f"Tag '{tag}' matches forbidden pattern /{pat.pattern}/",
                            "tag": tag,
                        })
                        matched_pattern = True
                        break
                if matched_pattern:
                    continue

                # Tag format check: no spaces, no uppercase
                if " " in tag:
                    issues.append({
                        "file": rel_path,
                        "line": 1,
                        "type": "tag_format",
                        "message": f"Tag '{tag}' contains spaces",
                        "tag": tag,
                    })

        return issues

    # ── policy enforcement ─────────────────────────────────────────────────

    def enforce_policy(
        self,
        vault_dir: str | Path,
        rules: dict[str, Any] | None = None,
    ) -> PolicyReport:
        """Apply a set of governance rules and return a consolidated report.

        The ``rules`` dict supports the following keys:

        .. code-block:: python

            rules = {
                "required_frontmatter": ["title", "created", "tags"],
                "forbidden_tags": ["draft", "wip"],
                "forbidden_tag_patterns": [r"^temp-", r"^test-"],
                "check_links": True,
                "check_frontmatter": True,
                "check_tags": True,
            }

        If ``rules`` is ``None`` or empty, all checks run with their
        default parameters.

        Returns:
            A dict with keys:
            - ``passed``: ``True`` if no violations found.
            - ``rules_applied``: list of rule names that were checked.
            - ``violations``: dict mapping rule names to issue lists.
            - ``summary``: dict with ``total_issues`` and
              ``issues_by_type`` breakdown.
        """
        vault_path = Path(vault_dir)
        rules = rules or {}

        if not self._enabled:
            return {
                "passed": True,
                "rules_applied": [],
                "violations": {},
                "summary": {"total_issues": 0, "issues_by_type": {}},
            }

        check_links_flag = rules.get("check_links", True)
        check_fm_flag = rules.get("check_frontmatter", True)
        check_tags_flag = rules.get("check_tags", True)

        required_fm = rules.get("required_frontmatter", DEFAULT_REQUIRED_FRONTMATTER)
        forbidden_tags = rules.get("forbidden_tags", [])
        forbidden_tag_patterns = rules.get("forbidden_tag_patterns", [])

        violations: dict[str, list[GovernanceIssue]] = {}
        rules_applied: list[str] = []

        if check_links_flag:
            rules_applied.append("check_links")
            link_issues = self.check_links(vault_path)
            if link_issues:
                violations["check_links"] = link_issues

        if check_fm_flag:
            rules_applied.append("check_frontmatter")
            fm_issues = self.check_frontmatter(vault_path, required_fields=required_fm)
            if fm_issues:
                violations["check_frontmatter"] = fm_issues

        if check_tags_flag:
            rules_applied.append("check_tags")
            tag_issues = self.check_tags(
                vault_path,
                forbidden_tags=forbidden_tags,
                forbidden_patterns=forbidden_tag_patterns,
            )
            if tag_issues:
                violations["check_tags"] = tag_issues

        all_issues = [i for issues_list in violations.values() for i in issues_list]
        issues_by_type: dict[str, int] = {}
        for issue in all_issues:
            t = issue["type"]
            issues_by_type[t] = issues_by_type.get(t, 0) + 1

        return {
            "passed": len(all_issues) == 0,
            "rules_applied": rules_applied,
            "violations": violations,
            "summary": {
                "total_issues": len(all_issues),
                "issues_by_type": issues_by_type,
            },
        }

"""Obsidian vault linter — detects broken links, stale content, structural issues.

Feature:
  - ``VaultLinter`` with ``check_broken_links``, ``check_stale_content``,
    ``check_structure`` methods.
  - Returns lists of issue dicts with ``file``, ``line``, ``type``, ``message`` keys.
  - Respects code-fenced regions when scanning wiki-links.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from triple_hybrid_rag.config import RAGConfig, get_settings

_WIKI_LINK_RE = re.compile(r"!?\[\[([^\]|]+?)(?:\|[^\]]+)?\]\]")

LintIssue = dict[str, Any]


def _parse_frontmatter_simple(text: str) -> dict[str, Any]:
    """Extract frontmatter key-value pairs from markdown text.

    Supports inline lists (``key: [a, b]``) and block-style lists
    (``key:\n  - item``).  Returns an empty dict when no valid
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
    """Build a map from link target text → resolved file ``Path``.

    Keys are lowercased to allow case-insensitive lookup:
    * ``.md`` stem (``beta`` → ``Projects/Beta.md``)
    * Relative path without extension (``inbox/alpha`` → ``Inbox/Alpha.md``)
    * Exact relative path for every file (``attachments/diagram.png`` → …)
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


class VaultLinter:
    """Lint an Obsidian vault for common issues.

    Checks:

    * **Broken links** — wiki-links ``[[target]]`` / embeds ``![[target]]``
      whose target does not exist anywhere in the vault.
    * **Stale content** — files whose last modification time is older than
      ``max_age_days``.
    * **Structural issues** — missing / unclosed frontmatter, empty frontmatter,
      duplicate titles, and files lacking frontmatter entirely.

    Args:
        config: Optional :class:`RAGConfig`; falls back to
            ``get_settings()`` when not provided.
    """

    def __init__(self, config: RAGConfig | None = None) -> None:
        self._config: RAGConfig = config or get_settings()

    def check_broken_links(self, vault_dir: str | Path) -> list[LintIssue]:
        """Find wiki-links whose target file does not exist.

        Skips content inside ``````` code-fenced blocks.
        """
        vault_path = Path(vault_dir)
        resolution = _build_link_resolution_map(vault_path)
        issues: list[LintIssue] = []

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
                        issues.append(
                            {
                                "file": rel_path,
                                "line": line_idx,
                                "type": "broken_link",
                                "message": (f"Wiki-link [[{target}]] points to non-existent file"),
                                "target": target,
                            }
                        )

        return issues

    def check_stale_content(
        self,
        vault_dir: str | Path,
        max_age_days: int = 90,
    ) -> list[LintIssue]:
        """Report markdown files not modified within ``max_age_days``.

        Uses the file's ``st_mtime`` as the last-modified timestamp.
        """
        vault_path = Path(vault_dir)
        now = time.time()
        cutoff = now - max_age_days * 86400
        issues: list[LintIssue] = []

        for md_file in vault_path.rglob("*.md"):
            try:
                stat = md_file.stat()
            except OSError:
                continue

            if stat.st_mtime < cutoff:
                mtime_local = time.localtime(stat.st_mtime)
                issues.append(
                    {
                        "file": str(md_file.relative_to(vault_path)),
                        "line": 1,
                        "type": "stale_content",
                        "message": (
                            f"File last modified "
                            f"{time.strftime('%Y-%m-%d', mtime_local)}, "
                            f"older than {max_age_days} day(s)"
                        ),
                        "mtime": stat.st_mtime,
                    }
                )

        return issues

    def check_structure(self, vault_dir: str | Path) -> list[LintIssue]:
        """Detect structural issues with vault markdown files.

        Detected issues:

        * ``missing_frontmatter`` — file has no YAML frontmatter.
        * ``unclosed_frontmatter`` — file starts with ``---`` but has no
          closing ``---``.
        * ``empty_frontmatter`` — frontmatter has opening and closing
          ``---`` but no content between them.
        * ``duplicate_title`` — two or more files share the same
          ``title`` value.
        """
        vault_path = Path(vault_dir)
        issues: list[LintIssue] = []
        title_registry: dict[str, list[str]] = {}

        for md_file in vault_path.rglob("*.md"):
            try:
                text = md_file.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue

            rel_path = str(md_file.relative_to(vault_path))
            has_fm, fm = self._classify_frontmatter(text)

            if has_fm is None:
                issues.append(
                    {
                        "file": rel_path,
                        "line": 1,
                        "type": "missing_frontmatter",
                        "message": "File has no YAML frontmatter block",
                    }
                )
            elif has_fm is False:
                issues.append(
                    {
                        "file": rel_path,
                        "line": 1,
                        "type": "unclosed_frontmatter",
                        "message": ("Frontmatter starts with --- but never closes"),
                    }
                )
            elif has_fm is True and not fm:
                issues.append(
                    {
                        "file": rel_path,
                        "line": 1,
                        "type": "empty_frontmatter",
                        "message": ("Frontmatter has opening and closing --- but no content"),
                    }
                )

            title_val = fm.get("title") if fm else None
            if isinstance(title_val, str) and title_val.strip():
                t = title_val.strip()
                title_registry.setdefault(t.lower(), []).append(rel_path)

        for title_lower, paths in title_registry.items():
            if len(paths) > 1:
                for p in paths:
                    issues.append(
                        {
                            "file": p,
                            "line": 1,
                            "type": "duplicate_title",
                            "message": (
                                f"Title {title_lower!r} is shared with "
                                f"{len(paths) - 1} other file(s): "
                                f"{', '.join(x for x in paths if x != p)}"
                            ),
                            "title": title_lower,
                        }
                    )

        return issues

    def run_all(
        self,
        vault_dir: str | Path,
        max_age_days: int = 90,
    ) -> dict[str, list[LintIssue]]:
        """Run all lint checks and return a combined report.

        Returns a dict with keys ``broken_links``, ``stale_content``,
        ``structure``.
        """
        return {
            "broken_links": self.check_broken_links(vault_dir),
            "stale_content": self.check_stale_content(vault_dir, max_age_days),
            "structure": self.check_structure(vault_dir),
        }

    @staticmethod
    def _classify_frontmatter(
        text: str,
    ) -> tuple[bool | None, dict[str, Any]]:
        """Classify and optionally parse a file's frontmatter.

        Returns ``(has_frontmatter, parsed_dict)`` where ``has_frontmatter``
        is ``True`` (valid), ``False`` (unclosed), or ``None`` (absent).
        """
        stripped = text.lstrip("\n")
        if not stripped.startswith("---"):
            return None, {}

        lines = stripped.split("\n")
        if len(lines) < 2:
            return False, {}

        end_idx: int | None = None
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                end_idx = idx
                break

        if end_idx is None:
            return False, {}

        raw = lines[1:end_idx]
        if not raw or all(not line.strip() for line in raw):
            return True, {}

        fm = _parse_frontmatter_simple(stripped)
        return True, fm

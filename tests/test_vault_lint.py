"""Tests for VaultLinter (vault_lint.py).

Uses the pre-existing ``tests/fixtures/obsidian_vault/`` directory
and ``tmp_path`` for synthetic scenarios.
No network, Docker, or API keys required.
"""

from __future__ import annotations

from pathlib import Path

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.export.vault_lint import VaultLinter

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "obsidian_vault"


def test_broken_links_detects_ghost_note() -> None:
    linter = VaultLinter(RAGConfig())
    issues = linter.check_broken_links(FIXTURE_DIR)

    ghost_note_issues = [i for i in issues if i["target"] == "Ghost Note"]
    assert len(ghost_note_issues) >= 1, (
        f"Expected at least 1 issue for Ghost Note, got {len(ghost_note_issues)}"
    )
    for issue in ghost_note_issues:
        assert issue["type"] == "broken_link"
        assert issue["file"] in ("Broken.md", "Projects/Alpha.md")


def test_valid_wiki_links_not_flagged() -> None:
    linter = VaultLinter(RAGConfig())
    issues = linter.check_broken_links(FIXTURE_DIR)

    targets = {i["target"] for i in issues}
    assert "Beta" not in targets, "[[Beta]] resolves to Projects/Beta.md and must not be flagged"
    assert "Inbox/Alpha" not in targets, (
        "[[Inbox/Alpha]] resolves to Inbox/Alpha.md and must not be flagged"
    )
    assert "Project Codename" not in targets, (
        "[[Project Codename]] resolves via alias and must not be flagged"
    )


def test_valid_embed_not_flagged() -> None:
    linter = VaultLinter(RAGConfig())
    issues = linter.check_broken_links(FIXTURE_DIR)

    targets = {i["target"] for i in issues}
    assert "Attachments/diagram.png" not in targets, (
        "![[Attachments/diagram.png]] exists and must not be flagged"
    )


def test_code_block_wiki_links_ignored() -> None:
    """Wiki-links inside ``` code fences must be skipped."""
    linter = VaultLinter(RAGConfig())
    issues = linter.check_broken_links(FIXTURE_DIR)

    inside_code = [i for i in issues if i["target"] in ("Ignored From Code", "ignored-code.png")]
    assert len(inside_code) == 0, f"Code-fenced links were flagged: {inside_code}"


def test_broken_links_empty_vault_no_issues(tmp_path: Path) -> None:
    linter = VaultLinter(RAGConfig())
    issues = linter.check_broken_links(tmp_path)
    assert issues == []


def test_stale_content_max_age_zero_reports_all(tmp_path: Path) -> None:
    (tmp_path / "old.md").write_text("# Old", encoding="utf-8")
    (tmp_path / "newer.md").write_text("# Newer", encoding="utf-8")

    linter = VaultLinter(RAGConfig())
    issues = linter.check_stale_content(tmp_path, max_age_days=0)
    assert len(issues) == 2
    for issue in issues:
        assert issue["type"] == "stale_content"
        assert issue["file"] in ("old.md", "newer.md")
        assert "mtime" in issue


def test_stale_content_max_age_large_reports_none(tmp_path: Path) -> None:
    (tmp_path / "fresh.md").write_text("# Fresh", encoding="utf-8")

    linter = VaultLinter(RAGConfig())
    issues = linter.check_stale_content(tmp_path, max_age_days=36500)
    assert issues == []


def test_stale_content_skips_non_markdown(tmp_path: Path) -> None:
    (tmp_path / "data.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG\r\n")

    linter = VaultLinter(RAGConfig())
    issues = linter.check_stale_content(tmp_path, max_age_days=0)
    assert issues == []


def test_stale_content_nested_directories(tmp_path: Path) -> None:
    sub = tmp_path / "sub" / "nested"
    sub.mkdir(parents=True)
    (sub / "deep.md").write_text("# Deep", encoding="utf-8")

    linter = VaultLinter(RAGConfig())
    issues = linter.check_stale_content(tmp_path, max_age_days=0)
    assert len(issues) == 1
    assert issues[0]["file"] == "sub/nested/deep.md"


def test_structure_missing_frontmatter_detected() -> None:
    """Inbox/Alpha.md and Projects/Beta.md have no frontmatter."""
    linter = VaultLinter(RAGConfig())
    issues = linter.check_structure(FIXTURE_DIR)

    missing = [i for i in issues if i["type"] == "missing_frontmatter"]
    missing_files = {i["file"] for i in missing}
    assert "Inbox/Alpha.md" in missing_files
    assert "Projects/Beta.md" in missing_files
    assert "Projects/Alpha.md" not in missing_files, "Projects/Alpha.md has valid frontmatter"


def test_structure_all_issue_types_in_report() -> None:
    """Verify the full structure check includes all expected types."""
    linter = VaultLinter(RAGConfig())
    issues = linter.check_structure(FIXTURE_DIR)

    issue_types = {i["type"] for i in issues}
    assert "missing_frontmatter" in issue_types


def test_structure_duplicate_title_uses_tmp(tmp_path: Path) -> None:
    a = tmp_path / "a.md"
    a.write_text("---\ntitle: Shared\n---\n# First", encoding="utf-8")
    b = tmp_path / "b.md"
    b.write_text("---\ntitle: Shared\n---\n# Second", encoding="utf-8")

    linter = VaultLinter(RAGConfig())
    issues = linter.check_structure(tmp_path)

    dup = [i for i in issues if i["type"] == "duplicate_title"]
    assert len(dup) == 2
    dup_files = {i["file"] for i in dup}
    assert dup_files == {"a.md", "b.md"}


def test_structure_unclosed_frontmatter(tmp_path: Path) -> None:
    (tmp_path / "open.md").write_text(
        "---\ntitle: Unclosed\nno closing fence\n",
        encoding="utf-8",
    )

    linter = VaultLinter(RAGConfig())
    issues = linter.check_structure(tmp_path)

    unclosed = [i for i in issues if i["type"] == "unclosed_frontmatter"]
    assert len(unclosed) == 1
    assert unclosed[0]["file"] == "open.md"


def test_structure_empty_frontmatter(tmp_path: Path) -> None:
    (tmp_path / "empty.md").write_text("---\n---\n# Empty", encoding="utf-8")

    linter = VaultLinter(RAGConfig())
    issues = linter.check_structure(tmp_path)

    empty = [i for i in issues if i["type"] == "empty_frontmatter"]
    assert len(empty) == 1
    assert empty[0]["file"] == "empty.md"


def test_run_all_returns_all_sections() -> None:
    linter = VaultLinter(RAGConfig())
    report = linter.run_all(FIXTURE_DIR, max_age_days=36500)

    assert "broken_links" in report
    assert "stale_content" in report
    assert "structure" in report


def test_run_all_broken_links_present() -> None:
    linter = VaultLinter(RAGConfig())
    report = linter.run_all(FIXTURE_DIR, max_age_days=36500)

    targets = {i["target"] for i in report["broken_links"]}
    assert "Ghost Note" in targets


def test_run_all_no_stale_with_large_max_age() -> None:
    linter = VaultLinter(RAGConfig())
    report = linter.run_all(FIXTURE_DIR, max_age_days=36500)
    assert report["stale_content"] == []

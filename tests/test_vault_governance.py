"""Tests for VaultGovernance (vault_governance.py).

Uses ``tmp_path`` for synthetic vault directories.
No network, Docker, or API keys required.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.export.vault_governance import (
    AGENT_SCHEMA_END,
    AGENT_SCHEMA_FILENAME,
    AGENT_SCHEMA_START,
    VaultGovernance,
    load_agent_schema_policy,
)

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "obsidian_vault"


# ── check_links tests ────────────────────────────────────────────────────────


def test_check_links_detects_broken_wiki_link() -> None:
    gov = VaultGovernance(RAGConfig())
    issues = gov.check_links(FIXTURE_DIR)

    ghost_issues = [i for i in issues if i.get("target") == "Ghost Note"]
    assert len(ghost_issues) >= 1
    for issue in ghost_issues:
        assert issue["type"] == "broken_link"
        assert issue["file"] in ("Broken.md", "Projects/Alpha.md")


def test_check_links_valid_links_not_flagged() -> None:
    gov = VaultGovernance(RAGConfig())
    issues = gov.check_links(FIXTURE_DIR)

    targets = {i.get("target") for i in issues}
    assert "Beta" not in targets, "[[Beta]] resolves via Projects/Beta.md"
    assert "Inbox/Alpha" not in targets, "[[Inbox/Alpha]] resolves via Inbox/Alpha.md"


def test_check_links_code_fenced_ignored() -> None:
    gov = VaultGovernance(RAGConfig())
    issues = gov.check_links(FIXTURE_DIR)

    code = [i for i in issues if i.get("target") in ("Ignored From Code", "ignored-code.png")]
    assert len(code) == 0, f"Code-fenced links were flagged: {code}"


def test_check_links_empty_vault_no_issues(tmp_path: Path) -> None:
    gov = VaultGovernance(RAGConfig())
    assert gov.check_links(tmp_path) == []


def test_check_links_valid_embed_not_flagged() -> None:
    gov = VaultGovernance(RAGConfig())
    issues = gov.check_links(FIXTURE_DIR)

    targets = {i.get("target") for i in issues}
    assert "Attachments/diagram.png" not in targets, (
        "![[Attachments/diagram.png]] exists and must not be flagged"
    )


# ── check_frontmatter tests ─────────────────────────────────────────────────


def test_check_frontmatter_missing_frontmatter_files(tmp_path: Path) -> None:
    (tmp_path / "no_fm.md").write_text("# Just content", encoding="utf-8")
    (tmp_path / "also_no_fm.md").write_text("Some text here", encoding="utf-8")

    gov = VaultGovernance(RAGConfig())
    issues = gov.check_frontmatter(tmp_path)

    missing_files = {i["file"] for i in issues}
    assert "no_fm.md" in missing_files
    assert "also_no_fm.md" in missing_files


def test_check_frontmatter_missing_required_fields(tmp_path: Path) -> None:
    (tmp_path / "partial.md").write_text("---\ntitle: Partial\n---\n# Content", encoding="utf-8")

    gov = VaultGovernance(RAGConfig())
    issues = gov.check_frontmatter(tmp_path, required_fields=["title", "created", "tags"])

    created_issues = [i for i in issues if i["field"] == "created"]
    tags_issues = [i for i in issues if i["field"] == "tags"]
    assert len(created_issues) >= 1
    assert len(tags_issues) >= 1
    title_issues = [i for i in issues if i["field"] == "title"]
    assert len(title_issues) == 0, "title is present and should not be flagged"


def test_check_frontmatter_compliant_file_no_issues(tmp_path: Path) -> None:
    (tmp_path / "good.md").write_text(
        "---\ntitle: Good\ntags: [test]\ncreated: 2025-01-01\n---\n# Content",
        encoding="utf-8",
    )

    gov = VaultGovernance(RAGConfig())
    issues = gov.check_frontmatter(tmp_path)
    assert issues == []


def test_check_frontmatter_empty_vault_no_issues(tmp_path: Path) -> None:
    gov = VaultGovernance(RAGConfig())
    assert gov.check_frontmatter(tmp_path) == []


def test_check_frontmatter_custom_required_fields(tmp_path: Path) -> None:
    (tmp_path / "note.md").write_text("---\ntitle: Note\n---\n# Content", encoding="utf-8")

    gov = VaultGovernance(RAGConfig())
    issues = gov.check_frontmatter(tmp_path, required_fields=["title", "author"])

    author_issues = [i for i in issues if i["field"] == "author"]
    assert len(author_issues) >= 1
    assert author_issues[0]["type"] in ("missing_frontmatter", "missing_field")


def test_check_frontmatter_empty_field_flagged(tmp_path: Path) -> None:
    """A field present but empty (tags: []) should be flagged."""
    (tmp_path / "empty_tags.md").write_text(
        "---\ntitle: E\ntags:\n---\n# Content", encoding="utf-8"
    )

    gov = VaultGovernance(RAGConfig())
    issues = gov.check_frontmatter(tmp_path, required_fields=["tags"])

    tag_issues = [i for i in issues if i["field"] == "tags"]
    assert len(tag_issues) >= 1


# ── check_tags tests ────────────────────────────────────────────────────────


def test_check_tags_forbidden_tag_detected(tmp_path: Path) -> None:
    (tmp_path / "bad.md").write_text(
        "---\ntags: [draft, published]\n---\n# Content", encoding="utf-8"
    )

    gov = VaultGovernance(RAGConfig())
    issues = gov.check_tags(tmp_path, forbidden_tags=["draft"])

    draft_issues = [i for i in issues if i["tag"] == "draft"]
    assert len(draft_issues) == 1
    assert draft_issues[0]["type"] == "forbidden_tag"


def test_check_tags_inline_tag_detected(tmp_path: Path) -> None:
    (tmp_path / "inline.md").write_text(
        "---\ntitle: Inline\n---\n# Content #wip\n\nMore text #draft",
        encoding="utf-8",
    )

    gov = VaultGovernance(RAGConfig())
    issues = gov.check_tags(tmp_path, forbidden_tags=["draft", "wip"])

    flagged = {i["tag"] for i in issues}
    assert "draft" in flagged
    assert "wip" in flagged


def test_check_tags_forbidden_pattern_detected(tmp_path: Path) -> None:
    (tmp_path / "pattern.md").write_text(
        "---\ntags: [temp-alpha, prod]\n---\n# Content", encoding="utf-8"
    )

    gov = VaultGovernance(RAGConfig())
    issues = gov.check_tags(tmp_path, forbidden_patterns=[r"^temp-"])

    temp_issues = [i for i in issues if i["tag"].startswith("temp-")]
    assert len(temp_issues) == 1
    assert temp_issues[0]["type"] == "forbidden_tag_pattern"


def test_check_tags_no_forbidden_tags_no_issues(tmp_path: Path) -> None:
    (tmp_path / "clean.md").write_text(
        "---\ntags: [published, stable]\n---\n# Clean", encoding="utf-8"
    )

    gov = VaultGovernance(RAGConfig())
    issues = gov.check_tags(tmp_path, forbidden_tags=["draft"])
    assert len(issues) == 0


def test_check_tags_code_fenced_inline_ignored(tmp_path: Path) -> None:
    (tmp_path / "codeblock.md").write_text(
        "---\ntitle: Code\n---\n```\n#draft-inside-code\n```\n#real-tag",
        encoding="utf-8",
    )

    gov = VaultGovernance(RAGConfig())
    issues = gov.check_tags(tmp_path, forbidden_tags=["draft-inside-code"])
    assert len(issues) == 0, "Tags inside code blocks must be ignored"


def test_check_tags_empty_vault_no_issues(tmp_path: Path) -> None:
    gov = VaultGovernance(RAGConfig())
    assert gov.check_tags(tmp_path) == []


# ── enforce_policy tests ─────────────────────────────────────────────────────


def test_enforce_policy_disabled_returns_passed(tmp_path: Path) -> None:
    """When disabled, policy status is explicit instead of a false pass."""
    config = RAGConfig(rag_vault_governance_enabled=False)
    gov = VaultGovernance(config)
    report = gov.enforce_policy(tmp_path)

    assert report["passed"] is None
    assert report["status"] == "disabled"
    assert report["rules_applied"] == []
    assert report["summary"]["total_issues"] == 0


def test_enforce_policy_detects_violations(tmp_path: Path) -> None:
    (tmp_path / "broken.md").write_text("---\ntitle: Broken\n---\n[[Ghost Note]]", encoding="utf-8")
    (tmp_path / "target.md").write_text("# Target", encoding="utf-8")

    config = RAGConfig(rag_vault_governance_enabled=True)
    gov = VaultGovernance(config)
    report = gov.enforce_policy(tmp_path)

    assert report["passed"] is False
    assert "check_frontmatter" in report["violations"] or "check_links" in report["violations"]


def test_enforce_policy_clean_vault_passes(tmp_path: Path) -> None:
    (tmp_path / "clean.md").write_text(
        "---\ntitle: Clean\ntags: [test]\ncreated: 2025-01-01\n---\n# Clean [[target]]",
        encoding="utf-8",
    )
    (tmp_path / "target.md").write_text(
        "---\ntitle: Target\ntags: [test]\ncreated: 2025-01-01\n---\n# Target",
        encoding="utf-8",
    )

    config = RAGConfig(rag_vault_governance_enabled=True)
    VaultGovernance(config).materialize_agent_schema(tmp_path)
    gov = VaultGovernance(config)
    report = gov.enforce_policy(tmp_path)

    assert report["passed"] is True
    assert report["summary"]["total_issues"] == 0


def test_enforce_policy_rules_applied_listed(tmp_path: Path) -> None:
    config = RAGConfig(rag_vault_governance_enabled=True)
    gov = VaultGovernance(config)
    report = gov.enforce_policy(tmp_path, rules={"check_links": True, "check_frontmatter": False})

    assert "check_links" in report["rules_applied"]
    assert "check_frontmatter" not in report["rules_applied"]
    assert "check_agent_schema" in report["rules_applied"]


def test_enforce_policy_selective_rules(tmp_path: Path) -> None:
    (tmp_path / "bad_tag.md").write_text(
        "---\ntitle: Bad\ntags: [draft]\ncreated: 2025-01-01\n---\n# Bad",
        encoding="utf-8",
    )

    config = RAGConfig(rag_vault_governance_enabled=True)
    gov = VaultGovernance(config)
    report = gov.enforce_policy(
        tmp_path,
        rules={
            "check_links": False,
            "check_frontmatter": False,
            "check_tags": True,
            "forbidden_tags": ["draft"],
        },
    )

    assert "check_tags" in report["rules_applied"]
    assert report["summary"]["total_issues"] == 2
    assert report["violations"]["check_tags"][0]["type"] == "forbidden_tag"
    assert report["violations"]["check_agent_schema"][0]["type"] == "missing_agent_schema"


def test_enforce_policy_summary_breakdown(tmp_path: Path) -> None:
    (tmp_path / "file.md").write_text("---\n# No fields\n---\n[[Nowhere]] #draft", encoding="utf-8")

    config = RAGConfig(rag_vault_governance_enabled=True)
    gov = VaultGovernance(config)
    report = gov.enforce_policy(
        tmp_path,
        rules={
            "forbidden_tags": ["draft"],
        },
    )

    summary = report["summary"]
    assert summary["total_issues"] > 0
    assert isinstance(summary["issues_by_type"], dict)


def test_enforce_policy_empty_vault_passes(tmp_path: Path) -> None:
    config = RAGConfig(rag_vault_governance_enabled=True)
    gov = VaultGovernance(config)
    gov.materialize_agent_schema(tmp_path)
    report = gov.enforce_policy(tmp_path)

    assert report["passed"] is True
    assert report["summary"]["total_issues"] == 0


def test_enforce_policy_rejects_unsupported_rule_keys(tmp_path: Path) -> None:
    config = RAGConfig(_env_file=None, rag_vault_governance_enabled=True)
    with pytest.raises(ValueError, match="Unsupported vault governance rule"):
        VaultGovernance(config).enforce_policy(tmp_path, rules={"check_agent_schema": False})


def test_load_agent_schema_policy_from_package() -> None:
    policy = load_agent_schema_policy()
    assert "Triple-Hybrid RAG Vault Agent Schema" in policy
    assert "Do not auto-resolve contradictory claims or relation disputes." in policy


def test_materialize_agent_schema_creates_valid_contract(tmp_path: Path) -> None:
    config = RAGConfig(_env_file=None, rag_vault_governance_enabled=True)
    gov = VaultGovernance(config)
    result = gov.materialize_agent_schema(tmp_path, tenant_id="tenant-a")

    assert result["written"] is True
    schema = tmp_path / AGENT_SCHEMA_FILENAME
    text = schema.read_text(encoding="utf-8")
    assert AGENT_SCHEMA_START in text
    assert AGENT_SCHEMA_END in text
    assert "tenant_id: tenant-a" in text
    assert gov.check_agent_schema(tmp_path) == []


def test_materialize_agent_schema_preserves_human_file_without_markers(tmp_path: Path) -> None:
    schema = tmp_path / AGENT_SCHEMA_FILENAME
    schema.write_text("# Human Contract\n\nDo not overwrite this.", encoding="utf-8")
    config = RAGConfig(_env_file=None, rag_vault_governance_enabled=True)

    result = VaultGovernance(config).materialize_agent_schema(tmp_path)

    assert result["written"] is False
    assert result["reason"] == "human_agent_schema_preserved"
    assert schema.read_text(encoding="utf-8") == "# Human Contract\n\nDo not overwrite this."


def test_materialize_agent_schema_updates_only_generated_block(tmp_path: Path) -> None:
    schema = tmp_path / AGENT_SCHEMA_FILENAME
    schema.write_text(
        f"human before\n{AGENT_SCHEMA_START}\nold generated\n{AGENT_SCHEMA_END}\nhuman after\n",
        encoding="utf-8",
    )
    config = RAGConfig(_env_file=None, rag_vault_governance_enabled=True)

    VaultGovernance(config).materialize_agent_schema(tmp_path)
    text = schema.read_text(encoding="utf-8")

    assert text.startswith("human before\n")
    assert text.endswith("\nhuman after\n")
    assert "old generated" not in text
    assert "Preserve human edits outside generated sections." in text


def test_enforce_policy_reports_missing_agent_schema(tmp_path: Path) -> None:
    (tmp_path / "clean.md").write_text(
        "---\ntitle: Clean\ntags: [test]\ncreated: 2025-01-01\n---\n# Clean",
        encoding="utf-8",
    )
    config = RAGConfig(_env_file=None, rag_vault_governance_enabled=True)

    report = VaultGovernance(config).enforce_policy(tmp_path)

    assert report["passed"] is False
    assert report["violations"]["check_agent_schema"][0]["type"] == "missing_agent_schema"


def test_governance_refuses_symlink_inside_vault(tmp_path: Path) -> None:
    (tmp_path / "target.md").write_text("x", encoding="utf-8")
    (tmp_path / "link.md").symlink_to(tmp_path / "target.md")
    config = RAGConfig(_env_file=None, rag_vault_governance_enabled=True)

    with pytest.raises(ValueError, match="symbolic links"):
        VaultGovernance(config).enforce_policy(tmp_path)

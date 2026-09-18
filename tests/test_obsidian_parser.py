# pyright: reportMissingTypeStubs=false
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import cast

import pytest

from triple_hybrid_rag.ingestion import ObsidianParseRequest, parse_obsidian_note
from triple_hybrid_rag.ingestion.loaders import DocumentLoader

FIXTURE_VAULT = Path(__file__).parent / "fixtures" / "obsidian_vault"


def _obsidian_metadata(parsed_metadata: dict[str, object]) -> dict[str, object]:
    return cast(dict[str, object], parsed_metadata["obsidian"])


def _parse_note(text: str, *, known_note_paths: list[str] | None = None):
    return parse_obsidian_note(
        ObsidianParseRequest(
            text=text,
            vault_id="vault-1",
            vault_name="Research Vault",
            note_path="Projects/Alpha Note.md",
            import_run_id="run-28",
            known_note_paths=known_note_paths or ["Projects/Referenced Note.md", "Daily/Today.md"],
        )
    )


def _links_without_origin(value: object) -> list[dict[str, object]]:
    links = cast(list[dict[str, object]], value)
    return [{key: val for key, val in link.items() if key != "origin"} for link in links]


def test_parse_obsidian_frontmatter_tags_aliases_links_and_metadata_contract() -> None:
    text = """---
tags: [project, "quoted tag"]
aliases:
  - Alpha
  - "Alpha Alias"
related: "[[Daily/Today]]"
---
# Overview

Body with #inline/tag and [[Referenced Note|ref alias]].
See [[Missing Note#Next Steps|missing alias]] and [[Block Note^abc123]].
![[attachments/diagram.png]]
[Markdown reference](notes/reference.md)
"""

    parsed = _parse_note(text)
    obsidian = _obsidian_metadata(parsed.metadata)

    assert parsed.body_text.startswith("# Overview")
    assert "tags:" not in parsed.body_text
    assert obsidian["vault_id"] == "vault-1"
    assert obsidian["vault_name"] == "Research Vault"
    assert obsidian["note_path"] == "Projects/Alpha Note.md"
    assert obsidian["note_title"] == "Alpha Note"
    assert obsidian["frontmatter"] == {
        "tags": ["project", "quoted tag"],
        "aliases": ["Alpha", "Alpha Alias"],
        "related": "[[Daily/Today]]",
    }
    assert obsidian["frontmatter_errors"] == []
    assert obsidian["tags"] == ["inline/tag", "project", "quoted tag"]
    assert obsidian["aliases"] == ["Alpha", "Alpha Alias"]
    assert obsidian["headings"] == [{"level": 1, "text": "Overview", "slug": "overview", "line": 1}]
    assert _links_without_origin(obsidian["wikilinks"]) == [
        {
            "target": "Block Note",
            "alias": None,
            "heading": None,
            "block_id": "abc123",
            "source": "body",
        },
        {
            "target": "Daily/Today",
            "alias": None,
            "heading": None,
            "block_id": None,
            "source": "frontmatter",
        },
        {
            "target": "Missing Note",
            "alias": "missing alias",
            "heading": "Next Steps",
            "block_id": None,
            "source": "body",
        },
        {
            "target": "Referenced Note",
            "alias": "ref alias",
            "heading": None,
            "block_id": None,
            "source": "body",
        },
    ]
    assert _links_without_origin(obsidian["embeds"]) == [
        {
            "target": "attachments/diagram.png",
            "alias": None,
            "heading": None,
            "block_id": None,
            "source": "body",
        }
    ]
    assert obsidian["markdown_links"] == [
        {"text": "Markdown reference", "target": "notes/reference.md"}
    ]
    assert obsidian["unresolved_links"] == [
        {"target": "Block Note", "normalized_target": "Block Note"},
        {"target": "Missing Note", "normalized_target": "Missing Note"},
    ]
    assert obsidian["source_kind"] == "obsidian_note"
    assert obsidian["source_hash"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert obsidian["import_run_id"] == "run-28"


def test_parse_obsidian_heading_links_and_fenced_code_false_positives() -> None:
    text = """# Main Heading

[[Daily/Today#Journal|today]]

```markdown
[[Ignored Note]] #ignored-tag ![[ignored.png]]
```

## Next Heading
"""

    parsed = _parse_note(text)
    obsidian = _obsidian_metadata(parsed.metadata)

    assert obsidian["headings"] == [
        {"level": 1, "text": "Main Heading", "slug": "main-heading", "line": 1},
        {"level": 2, "text": "Next Heading", "slug": "next-heading", "line": 9},
    ]
    assert obsidian["tags"] == []
    assert obsidian["embeds"] == []
    assert _links_without_origin(obsidian["wikilinks"]) == [
        {
            "target": "Daily/Today",
            "alias": "today",
            "heading": "Journal",
            "block_id": None,
            "source": "body",
        }
    ]
    assert obsidian["unresolved_links"] == []


def test_parse_obsidian_link_origins_use_body_text_offsets_and_preserve_repeats() -> None:
    text = """---
related: "[[Front Matter]]"
---
Intro [[Repeated]] then [[Repeated]].

```markdown
[[Ignored]]
```

![[Repeated]]
"""

    parsed = _parse_note(text, known_note_paths=[])
    obsidian = _obsidian_metadata(parsed.metadata)
    links = cast(list[dict[str, object]], obsidian["wikilinks"])
    repeated = [link for link in links if link["target"] == "Repeated"]

    assert len(repeated) == 2
    assert "[[Ignored]]" not in str(links)
    for link in repeated:
        origin = cast(dict[str, object], link["origin"])
        assert origin["schema_version"] == "obsidian-link-origin/v1"
        assert origin["source_domain"] == "body"
        assert origin["raw_text"] == "[[Repeated]]"
        start = cast(int, origin["char_start"])
        end = cast(int, origin["char_end"])
        assert parsed.body_text[start:end] == "[[Repeated]]"

    embed = cast(list[dict[str, object]], obsidian["embeds"])[0]
    embed_origin = cast(dict[str, object], embed["origin"])
    assert (
        parsed.body_text[
            cast(int, embed_origin["char_start"]) : cast(int, embed_origin["char_end"])
        ]
        == "![[Repeated]]"
    )

    frontmatter = next(link for link in links if link["target"] == "Front Matter")
    frontmatter_origin = cast(dict[str, object], frontmatter["origin"])
    assert frontmatter_origin == {
        "schema_version": "obsidian-link-origin/v1",
        "source_domain": "frontmatter",
        "char_start": None,
        "char_end": None,
        "line_start": 1,
        "line_end": 1,
        "raw_text": "[[Front Matter]]",
    }


def test_parse_obsidian_malformed_yaml_is_recoverable() -> None:
    text = """---
tags: [broken
this is not yaml
---
# Body Survives

[[Missing]]
"""

    parsed = _parse_note(text, known_note_paths=[])
    obsidian = _obsidian_metadata(parsed.metadata)

    assert parsed.body_text.startswith("# Body Survives")
    assert obsidian["frontmatter"] == {}
    assert obsidian["frontmatter_errors"] == ["line 2: expected key: value"]
    assert _links_without_origin(obsidian["wikilinks"]) == [
        {
            "target": "Missing",
            "alias": None,
            "heading": None,
            "block_id": None,
            "source": "body",
        }
    ]
    assert obsidian["unresolved_links"] == [{"target": "Missing", "normalized_target": "Missing"}]


def test_fixture_vault_covers_aliases_duplicates_embeds_unresolved_and_code_fences() -> None:
    known_paths = sorted(
        path.relative_to(FIXTURE_VAULT).as_posix() for path in FIXTURE_VAULT.rglob("*.md")
    )
    alpha_text = (FIXTURE_VAULT / "Projects" / "Alpha.md").read_text(encoding="utf-8")

    parsed = parse_obsidian_note(
        ObsidianParseRequest(
            text=alpha_text,
            vault_id="fixture-vault",
            vault_name="Fixture Vault",
            note_path="Projects/Alpha.md",
            known_note_paths=known_paths,
            import_run_id="fixture-run",
        )
    )
    obsidian = _obsidian_metadata(parsed.metadata)

    assert obsidian["aliases"] == ["Project Codename"]
    assert obsidian["tags"] == ["alpha", "project"]
    assert _links_without_origin(obsidian["embeds"]) == [
        {
            "target": "Attachments/diagram.png",
            "alias": None,
            "heading": None,
            "block_id": None,
            "source": "body",
        }
    ]
    assert {link["target"] for link in cast(list[dict[str, object]], obsidian["wikilinks"])} == {
        "Beta",
        "Ghost Note",
        "Inbox/Alpha",
    }
    assert obsidian["unresolved_links"] == [
        {"target": "Ghost Note", "normalized_target": "Ghost Note"}
    ]
    assert "Ignored From Code" not in str(obsidian["wikilinks"])
    assert "ignored/tag" not in cast(list[str], obsidian["tags"])


def test_fixture_vault_malformed_frontmatter_keeps_body_and_error_metadata() -> None:
    broken_text = (FIXTURE_VAULT / "Broken.md").read_text(encoding="utf-8")

    parsed = parse_obsidian_note(
        ObsidianParseRequest(
            text=broken_text,
            vault_id="fixture-vault",
            vault_name="Fixture Vault",
            note_path="Broken.md",
            known_note_paths=[],
            import_run_id="fixture-run",
        )
    )
    obsidian = _obsidian_metadata(parsed.metadata)

    assert parsed.body_text.startswith("# Broken Frontmatter")
    assert obsidian["frontmatter"] == {}
    assert obsidian["frontmatter_errors"] == ["line 2: expected key: value"]
    assert obsidian["unresolved_links"] == [
        {"target": "Ghost Note", "normalized_target": "Ghost Note"}
    ]


@pytest.mark.parametrize(
    "note_path",
    [
        "/home/user/vault/private.md",
        "C:/Users/name/Vault/note.md",
        r"C:\Users\name\Vault\note.md",
        "//server/share/Vault/note.md",
        r"\\server\share\Vault\note.md",
    ],
)
def test_obsidian_note_path_rejects_absolute_host_paths(note_path: str) -> None:
    with pytest.raises(ValueError, match="vault-relative"):
        _ = parse_obsidian_note(
            ObsidianParseRequest(
                text="body",
                vault_id="vault-1",
                vault_name="Vault",
                note_path=note_path,
            )
        )


def test_obsidian_note_path_accepts_vault_relative_posix_paths() -> None:
    parsed = parse_obsidian_note(
        ObsidianParseRequest(
            text="body",
            vault_id="vault-1",
            vault_name="Vault",
            note_path="Projects/Alpha Note.md",
        )
    )

    obsidian = _obsidian_metadata(parsed.metadata)
    assert obsidian["note_path"] == "Projects/Alpha Note.md"


def test_generic_markdown_loader_remains_plain_text(tmp_path: Path) -> None:
    source = tmp_path / "note.md"
    _ = source.write_text(
        "---\ntags: [plain]\n---\n# Plain Markdown\n[[Not Parsed]]", encoding="utf-8"
    )

    loaded = DocumentLoader().load(source)

    assert loaded.error is None
    assert loaded.pages[0].text.startswith("---\ntags: [plain]")
    assert loaded.metadata == {"char_count": len(loaded.pages[0].text)}
    assert "obsidian" not in loaded.metadata

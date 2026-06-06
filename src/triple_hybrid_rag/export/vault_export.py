"""Obsidian-compatible markdown vault export from ingested documents.

Exports documents as markdown notes with YAML frontmatter (tags, created,
source, aliases), Obsidian wiki-links between related documents, and
edit-preserving merge behaviour for existing vault files.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from triple_hybrid_rag.config import RAGConfig, get_settings

if TYPE_CHECKING:
    from triple_hybrid_rag.types import Document

_SAFE_SEGMENT_RE = re.compile(r"[^\w-]+", re.UNICODE)
_FRONTMATTER_BOUNDARY = re.compile(r"^---\s*$", re.MULTILINE)


def _slugify_title(title: str, *, fallback: str = "untitled", max_length: int = 72) -> str:
    """Return a deterministic lowercase ASCII slug for vault filenames."""
    normalized = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode("ascii")
    slug = _SAFE_SEGMENT_RE.sub("-", normalized.lower()).strip("-")
    if not slug:
        slug = fallback
    return slug[:max_length].strip("-") or fallback


def _parse_frontmatter(markdown_text: str) -> tuple[dict[str, Any], str]:
    """Extract YAML frontmatter and body content from markdown text.

    Returns (frontmatter_dict, body_text). If no frontmatter is found,
    returns an empty dict and the original text.
    """
    stripped = markdown_text.lstrip("\n")
    if not stripped.startswith("---"):
        return {}, markdown_text

    lines = stripped.split("\n")
    if len(lines) < 2:
        return {}, markdown_text

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break

    if end_idx is None:
        return {}, markdown_text

    raw_yaml = "\n".join(lines[1:end_idx])
    body = "\n".join(lines[end_idx + 1 :])

    parsed: dict[str, Any] = {}
    for line in raw_yaml.split("\n"):
        stripped_line = line.strip()
        if not stripped_line or ":" not in stripped_line:
            continue
        key, _, value = stripped_line.partition(":")
        key = key.strip()
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            inner = value[1:-1].strip()
            if inner:
                parsed[key] = [item.strip().strip("\"'") for item in inner.split(",")]
            else:
                parsed[key] = []
        elif value.startswith('"') and value.endswith('"'):
            parsed[key] = value[1:-1]
        elif value.startswith("'") and value.endswith("'"):
            parsed[key] = value[1:-1]
        else:
            try:
                parsed[key] = int(value)
            except ValueError:
                try:
                    parsed[key] = float(value)
                except ValueError:
                    parsed[key] = value

    return parsed, body


def _serialize_frontmatter(frontmatter: dict[str, Any]) -> str:
    """Serialize a dict into YAML frontmatter lines embedded between --- fences."""
    lines = ["---"]
    for key, value in frontmatter.items():
        if isinstance(value, list):
            items = ", ".join(repr(item) if isinstance(item, str) else str(item) for item in value)
            lines.append(f"{key}: [{items}]")
        elif isinstance(value, str) and ("'" in value or '"' in value or ":" in value):
            escaped = value.replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'{key}: "{escaped}"')
        elif isinstance(value, str):
            lines.append(f"{key}: {value}")
        elif isinstance(value, datetime):
            lines.append(f"{key}: {value.isoformat()}")
        else:
            lines.append(f"{key}: {value}")
    lines.append("---\n\n")
    return "\n".join(lines)


def _extract_tags(doc: Document) -> list[str]:
    """Collect tags from document tags field and metadata."""
    tags: list[str] = list(doc.tags)

    metadata = doc.metadata or {}
    for key in ("tags", "categories", "keywords", "topics"):
        raw = metadata.get(key)
        if isinstance(raw, list):
            for item in raw:
                tag = str(item).strip()
                if tag and tag not in tags:
                    tags.append(tag)
        elif isinstance(raw, str) and raw.strip():
            for part in re.split(r"[,;]+", raw):
                tag = part.strip()
                if tag and tag not in tags:
                    tags.append(tag)
    return tags


def _build_title_map(docs: list[Document]) -> dict[str, str]:
    """Build a lookup from document display title to vault filename slug.

    When multiple documents share the same title, slugs are disambiguated
    with a numeric suffix (``-2``, ``-3``, etc).
    """
    used: dict[str, int] = {}
    title_map: dict[str, str] = {}

    for doc in docs:
        title = (doc.title or doc.file_name or str(doc.id)).strip()
        base = _slugify_title(title)
        count = used.get(base, 0) + 1
        used[base] = count
        slug = base if count == 1 else f"{base}-{count}"
        title_map[title] = slug

    return title_map


def _resolve_wiki_links(text: str, title_map: dict[str, str]) -> str:
    """Replace known document titles in text with Obsidian wiki-links."""
    result = text
    for title, slug in sorted(title_map.items(), key=lambda x: -len(x[0])):
        pattern = re.compile(r"\b" + re.escape(title) + r"\b")
        result = pattern.sub(f"[[{slug}]]", result)
    return result


class VaultExporter:
    """Export ingested documents as an Obsidian-compatible markdown vault.

    Generates markdown notes with YAML frontmatter (tags, created, source,
    aliases), Obsidian wiki-links between documents, and preserves user edits
    when target files already exist.

    Args:
        config: Optional RAGConfig for vault export settings.
        content_lookup: Optional async callable that returns document body text
            given a Document; defaults to metadata extraction.
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        content_lookup: Callable[[Document], str | None] | None = None,
    ) -> None:
        self._config = config or get_settings()
        self._content_lookup = content_lookup or self._default_content

    @staticmethod
    def _default_content(doc: Document) -> str:
        """Extract content text from document metadata."""
        metadata = doc.metadata or {}
        for key in ("text", "content", "body", "raw_text", "summary"):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        title = doc.title or doc.file_name or str(doc.id)
        return f"# {title}\n\n*Source: {doc.file_name or doc.file_path or 'unknown'}*"

    async def export_document(
        self,
        doc: Document,
        *,
        title_map: dict[str, str] | None = None,
        existing_body: str | None = None,
    ) -> str:
        """Generate Obsidian-compatible markdown for a single document.

        Args:
            doc: The document to export.
            title_map: Optional mapping of document titles to vault filename slugs
                for wiki-link resolution.
            existing_body: Optional pre-existing body content to preserve
                (used for edit-preserving merge).

        Returns:
            Obsidian-compatible markdown string with YAML frontmatter.
        """
        tags = _extract_tags(doc)
        created = doc.created_at
        if created.tzinfo is None:
            created = created.replace(tzinfo=UTC)
        source = doc.file_path or doc.file_name or str(doc.id)
        aliases: list[str] = []
        if doc.metadata:
            alt_names = doc.metadata.get("aliases") or doc.metadata.get("alternate_names")
            if isinstance(alt_names, list):
                aliases = [str(a).strip() for a in alt_names if str(a).strip()]
            elif isinstance(alt_names, str) and alt_names.strip():
                aliases = [a.strip() for a in re.split(r"[,;]+", alt_names) if a.strip()]

        frontmatter: dict[str, Any] = {
            "title": (doc.title or doc.file_name or str(doc.id)),
            "created": created.isoformat(),
            "source": source,
        }
        if tags:
            frontmatter["tags"] = tags
        if aliases:
            frontmatter["aliases"] = aliases

        body = existing_body if existing_body is not None else (self._content_lookup(doc) or "")
        if title_map and body:
            body = _resolve_wiki_links(body, title_map)

        return _serialize_frontmatter(frontmatter) + body

    async def export_vault(
        self,
        docs: list[Document],
        output_dir: str | Path | None = None,
    ) -> int:
        """Export a list of documents as an Obsidian vault.

        Creates markdown files under the configured vault export directory,
        tenant-scoped. Preserves user edits in existing files.

        Args:
            docs: Documents to export.
            output_dir: Optional override for the export directory. Defaults to
                the configured ``rag_vault_export_dir``.

        Returns:
            Number of files written (created or updated).
        """
        if not self._config.rag_vault_export_enabled:
            return 0

        target = Path(output_dir or self._config.rag_vault_export_dir)
        title_map = _build_title_map(docs)

        slug_counters: dict[str, int] = {}
        file_count = 0
        for doc in docs:
            tenant = doc.tenant_id or "default"
            title = (doc.title or doc.file_name or str(doc.id)).strip()
            base = _slugify_title(title)
            slug_counters[base] = slug_counters.get(base, 0) + 1
            count = slug_counters[base]
            slug = base if count == 1 else f"{base}-{count}"
            file_path = target / tenant / f"{slug}.md"

            existing_body: str | None = None
            if file_path.exists():
                try:
                    existing_frontmatter, existing_body = _parse_frontmatter(
                        file_path.read_text(encoding="utf-8")
                    )
                    if existing_body:
                        _ = existing_frontmatter  # frontmatter is regenerated
                except (OSError, UnicodeDecodeError):
                    existing_body = None

            markdown = await self.export_document(doc, title_map=title_map)
            if existing_body and existing_body.strip():
                markdown = markdown.rstrip("\n") + "\n\n" + existing_body.strip() + "\n"

            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(markdown, encoding="utf-8")
            file_count += 1

        return file_count

    async def export_answer(
        self,
        answer_text: str,
        query: str,
        sources: list[str],
        vault_dir: str | Path | None = None,
        tags: list[str] | None = None,
    ) -> str | None:
        """Persist a RAG answer as an Obsidian-compatible markdown note.

        Creates a file named ``answers/<slug>.md`` under the configured vault
        directory (or ``vault_dir`` override). The note includes YAML frontmatter
        (title, tags, date, sources), a query section, the answer body, and
        wiki-linked sources.

        Args:
            answer_text: The generated answer text.
            query: The original user query.
            sources: List of source identifiers (document titles or paths) to
                link as Obsidian wiki-links.
            vault_dir: Optional override for the target directory. Defaults to
                the configured ``rag_vault_export_dir``.
            tags: Optional extra tags merged into frontmatter. Always includes
                ``"answer"`` and ``"rag"``.

        Returns:
            The absolute path to the written answer note as a string, or
            ``None`` if answer filing is disabled.
        """
        if not self._config.rag_vault_answer_filing_enabled:
            return None

        target = Path(vault_dir or self._config.rag_vault_export_dir)
        now = datetime.now(UTC)

        title = f"Answer: {query}"
        slug = _slugify_title(title)
        answer_tags = ["answer", "rag"]
        if tags:
            for t in tags:
                if t not in answer_tags:
                    answer_tags.append(t)

        frontmatter: dict[str, Any] = {
            "title": title,
            "created": now.isoformat(),
            "tags": answer_tags,
        }
        if sources:
            frontmatter["sources"] = sources

        # Build answer note body
        body_parts: list[str] = [
            f"## Query\n\n{query}\n",
            f"## Answer\n\n{answer_text}\n",
        ]

        if sources:
            source_lines = "\n".join(
                f"- [[{_slugify_title(s)}|{s}]]" for s in sources
            )
            body_parts.append(f"## Sources\n\n{source_lines}\n")

        body = "\n".join(body_parts)

        markdown = _serialize_frontmatter(frontmatter) + body

        answers_dir = target / "answers"
        answers_dir.mkdir(parents=True, exist_ok=True)
        file_path = answers_dir / f"{slug}.md"
        file_path.write_text(markdown, encoding="utf-8")

        return str(file_path.resolve())

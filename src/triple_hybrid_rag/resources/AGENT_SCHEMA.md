# Triple-Hybrid RAG Vault Agent Schema

This vault policy is a local contract for agents that read or update exported
markdown notes. It is intentionally repository-native and does not depend on an
external service.

## Required Behavior

- Preserve human edits outside generated sections.
- Do not rewrite custom frontmatter keys unless a caller explicitly owns that key.
- Keep disputed claims side by side with review status, evidence, and provenance.
- Do not auto-resolve contradictory claims or relation disputes.
- Preserve document identifiers, occurrence identifiers, citations, evidence IDs,
  source URIs, and tenant identifiers when exporting or refiling notes.
- Treat missing provenance as a blocking validation issue for graph or claim writes.
- Refuse symlinked vault paths and directory traversal.

## Generated Sections

Generated content may be replaced only between these markers:

```text
<!-- thr:generated:start -->
<!-- thr:generated:end -->
```

Agent governance content may be replaced only between these markers:

```text
<!-- thr:agent-schema:start -->
<!-- thr:agent-schema:end -->
```

Everything outside those ranges is owned by the human vault maintainer.

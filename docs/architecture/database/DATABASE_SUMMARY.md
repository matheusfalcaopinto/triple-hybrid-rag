# Database Summary

## Overview

The current baseline uses Supabase/Postgres schema in `database/schema.sql` for CRM, calls, communication events, calendar connections, and simple textual knowledge records.

The old SQLite CRM summary and vector/RAG schema notes are obsolete. RAG/vector migrations were intentionally removed as part of the fresh baseline cleanup.

## Core Tables

| Table | Purpose |
|-------|---------|
| `organizations` | Tenant records and settings |
| `profiles` | Supabase-auth-linked user profiles |
| `agents` | Voice agent configuration records |
| `customers` | CRM contacts, lead status, language/timezone, WhatsApp metadata |
| `calls` | Call history, transcript, summary, sentiment, outcome, metadata |
| `customer_facts` | Facts learned during conversations |
| `action_items` | Follow-up tasks from calls |
| `call_scripts` | Scripted call flows and objection handlers |
| `knowledge_base` | Simple textual knowledge articles |
| `communication_events` | Email/WhatsApp/event audit trail |
| `org_calendar_connections` | Organization calendar attendees and working-hours config |

## Knowledge Table Policy

`knowledge_base` is intentionally textual in this baseline:

- kept: `category`, `title`, `content`, `keywords`, `source_document`, `access_count`, timestamps
- removed: vector columns, vector indexes, graph tables, chunk tables, embedding dimensions, pgvector extension requirement

The `search_knowledge_base` tool may query textual records directly. External RAG integration is future work and should not be inferred from this table.

## RLS And Helpers

The baseline keeps row-level-security helpers such as `get_my_org_id()` and `is_super_admin()`. Preserve organization scoping when editing CRM or knowledge tables.

## Verification

```bash
python - <<'PY'
from pathlib import Path
schema = Path('database/schema.sql').read_text()
assert 'create table knowledge_base' in schema.lower()
for token in ['vector_' + 'embedding', 'rag_' + 'documents', 'rag_child_' + 'chunks', 'rag_parent_' + 'chunks']:
    assert token not in schema
print('schema baseline ok')
PY
```

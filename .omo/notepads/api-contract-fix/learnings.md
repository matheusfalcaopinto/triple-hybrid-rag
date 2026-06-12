# Learnings - api-contract-fix

## Codebase Patterns
- `from_rag_config()` pattern: classmethod taking `RAGConfig | None`, uses `TYPE_CHECKING` guard for import
- Canonical template: `src/triple_hybrid_rag/ingestion/dedup.py:147-161`
- Config fields use `Field(default=..., description=...)`
- Fakes use `*` keyword-only marker for `fake_store_chunks`
- Real `_store_chunks` sig: `parent_chunks, child_chunks, title, category, knowledge_base_id, stats, progress_callback`

## Initial State (2026-06-06T19:46:00Z)
- 9 implementation tasks, 0 completed
- 3 parallel waves: Wave1 (1,2,3), Wave2 (4,5,6), Wave3 (7,8,9)

## Tasks 6-9 Completed (2026-06-06)
- File modified: `src/triple_hybrid_rag/retrieval/agentic_rag.py` (~600 → ~1016 lines)
- All 23 tests PASS (9 agentic_rag, 8 sandbox, 6 checkpointing)
- No regressions in fusion/retrieval_enhancements/retrieval_pipeline tests (41 pass)
- 4 pre-existing corrective_rag failures (CRAGConfig signature mismatch) — unrelated

### Key implementation details:
- `_parse_action()` enhanced to handle 4 formats: plain text, JSON, XML, "Final Answer:"
- `run_events()` capture must be sync (`def capture`, not `async def`) since `on_event` is `Callable[[AgentEvent], None]`
- Denied-tool path needs explicit `observation = f"Tool error: {decision.reason}"` before step construction
- `_save_checkpoint()` takes `reason=` kwarg to differentiate in-loop saves ("after_tool_execution") from final save ("final")
- `_safe_eval()` casts to `float()` so `str(5.0)` → `"5.0"` not `"5"`
- `ChatStore` Protocol uses `*args, **kwargs` to support both multi-param (`_FakeCheckpointStore`) and single-param (`_SimpleCheckpointStore`) signatures
- Checkpoint load unwraps record objects via `hasattr(state, 'state')`

# Draft: Qwen LLM 8087 Provider Surfaces

## Requirements (confirmed)
- User clarified: “both create wizard, profile and advanced readness part” must use port `8087` for `Qwen3.5-4B-Q4_K_M`.

## Technical Decisions
- Treat Qwen3.5 chat LLM as the OpenAI-compatible/local-server LLM endpoint on `https://localhost:8087/v1`.
- Keep Local VRAG embed/rerank/OCR on `https://localhost:9443`; do not move non-LLM Local VRAG services to 8087.
- Update all three dashboard surfaces: launch/create wizard defaults, saved profile display/default data, and advanced readiness provider diagnostics.

## Research Findings
- `dashboard/frontend/src/components/ProviderConfig.tsx`: create wizard fallback has Local VRAG on `9443` and Ollama/local server on `8087`; profile cards render `profile.base_url` directly.
- `dashboard/backend/main.py`: catalog currently sets Local VRAG default base URL from `config.local_vrag_api_base` and OpenAI-compatible from `config.openai_base_url`; advanced diagnostics maps `provider_kind == "llm" && provider_name == "local_vrag"` to `local_vrag_api_base` at lines 4392-4394.
- `dashboard/backend/main.py`: advanced readiness config field map for generic `llm` uses `openai_base_url` at lines 4363-4367, while local_vrag LLM special-case overrides that to `local_vrag_api_base`.
- `dashboard/frontend/e2e/task34-mocked-dashboard-contract.spec.ts`: mocked catalog still represents Local VRAG as `9443`, and Ollama/local server as `8087`.

## Open Questions
- None blocking. User explicitly specified all dashboard/provider LLM surfaces should use 8087.

## Scope Boundaries
- INCLUDE: create wizard defaults/catalog, profile creation/display defaults, advanced readiness/provider diagnostics for LLM Qwen3.5.
- EXCLUDE: embed/rerank/OCR `local_vrag_api_base` on 9443, external Anthropic/OpenAI cloud defaults, `.env` writes.

"""Build an inventory from the read-only snapshot; does not modify runtime files."""

import ast
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path('/mnt/nvme1tb/repos/triple-hybrid-rag')
OUT = Path(__file__).parent
snapshot = json.loads((OUT / 'registry-snapshot.json').read_text())
ledger_text = (ROOT / 'docs/FEATURE_LEDGER.md').read_text()
ledger = json.loads(ledger_text.split('```yaml\n')[1].split('\n```')[0])
features = {f['id']: f for f in ledger['features']}
C = 'src/triple_hybrid_rag/capabilities.py'
R = 'src/triple_hybrid_rag/evaluation/runtime_runner.py'
H = 'src/triple_hybrid_rag/evaluation/harness.py'
P = 'src/triple_hybrid_rag/policy.py'
CFG = 'src/triple_hybrid_rag/config.py'

alias_lines = {6:1319,7:1320,28:1335,45:1347,46:1336,58:1337,64:1338,66:1341,85:1323,152:1342}
runtime_ready = {8,9,16,17,18}
retrieval_adapter = {5,10,11,12,19}
fixture_oracles = {24,78,84,166}

# These are observations of existing source, not newly defined acceptance criteria.
notes = {
5:'Deterministic BM25 ranking oracle; reuse retrieval metric implementation, add a BM25-specific trace validator.',
6:'Adaptive fusion is aliased to search depth. Confirm identity and budget scope; define fusion quality cases.',
7:'Adaptive routing is aliased to retrieve-then-verify. Confirm identity; route choices are tested, verifier quality is not the same contract.',
8:'Existing query-expansion trace validator plus retrieval metrics; judged corpus, real measurements, all-interface artifacts remain required.',
9:'Existing HyDE trace validator plus retrieval metrics; judged corpus, real measurements, all-interface artifacts remain required.',
10:'Injected sparse-model behavior oracle; reuse retrieval metrics, add SPLADE-specific exercise proof and optional-model cases.',
11:'Retrieval metrics reusable; stage calibration and fake-clock latency tested. Real stage latency/calls and exercise validator still required.',
12:'Stage calibration/fake-clock budget oracle exists; ledger 500 ms is not the stage budget. Define stage-contract acceptance.',
13:'Grounded reflection/critique assertions exist; answer-quality metric/corpus and acceptance thresholds must be defined.',
14:'Confidence, contradiction and web-fallback behavior exists; define correction benefit and grounding evaluation.',
15:'Tool allow/deny, timeout and redaction assertions exist; define agent-security/answer evaluation and effect budget measurements.',
16:'Existing diversity trace validator plus retrieval metrics; source-concentration/MMR/DPP assertions can supplement a judged corpus.',
17:'Existing compression trace validator plus retrieval metrics; token/text budget assertions do not measure semantic retention alone.',
18:'Existing batch trace validator plus retrieval metrics; coalescing/call reuse and tenant boundaries need batch-specific artifact cases.',
19:'Cache invalidation oracle exists; retrieval metrics can prove quality parity, but cache exercise/gain scope needs definition.',
20:'Trace export/redaction assertions exist; define export completeness/delivery evaluation, not retrieval quality alone.',
24:'Four-query semantic-boundary fixture measures quality=1.0 and beats fixed windows; reuse this exact fixture oracle, define broader acceptance.',
27:'Injected OCR switching oracle and configurable quality cutoff exist; no real-backend accuracy acceptance metric is established here.',
28:'Ledger feature is embeddings, registry capability/gate is retrieval. Resolve identity before adopting retrieval budgets/metrics.',
29:'Batch endpoint/call-count/vector-shape assertions exist; define batch correctness and measured performance acceptance scope.',
34:'Exact hash and approximate Jaccard/cosine decision thresholds exist; dedup decision cutoffs are not precision/recall acceptance thresholds.',
35:'OCR decision cutoff 0.7 and rejection fixtures exist; define transcript/table truth and real OCR quality acceptance separately.',
37:'Parsed-code/provenance persistence and flag-security tests exist; define code-ingestion completeness/security evaluation.',
40:'PDF per-page fallback cutoff 20 chars exists; this is a routing parameter, not OCR accuracy acceptance.',
42:'Tenant/provenance/canonical-write adapter assertions exist; define real PuppyGraph query parity and failure acceptance.',
43:'Tenant CRUD/rollback/driver assertions exist; define real Neo4j query parity and persistence evaluation.',
45:'Write serialization is aliased to multimodal KG. Serialization non-overlap oracle exists; KG quality budget is a different scope.',
46:'Triple provenance is aliased to citation URL health. Audit/link assertions exist; URL/security metric cannot substitute provenance correctness.',
50:'Graph characterization binding is not an ontology-suggestion quality oracle; define review/promotion correctness and evidence cases.',
51:'Corroboration, occurrence provenance and tenant review assertions exist; define promotion quality and safety evaluation.',
52:'Graph characterization binding does not establish blind-voting/keep-both evaluation; task-specific contract is needed.',
54:'Valid-time/learned-time/filter assertions exist; define temporal correctness acceptance using those fixtures.',
58:'Claim chains are aliased to graph-text localization. Chain/link assertions exist; resolve semantic contract before using localization budget.',
62:'Exact five-layer/edge-type and traversal assertions exist; define hierarchical query correctness acceptance.',
63:'Granger edge tests assert output structure; causal significance parameters are algorithm settings, not model-accuracy gates.',
64:'ReAct is aliased to planner/executor/verifier. Tool/workflow bindings exist; define actual ReAct execution/effect evaluation.',
66:'Tool registry is aliased to abstain/clarify. Schema/assignment/flag oracles exist; abstention quality budget does not describe this feature.',
70:'Configurable usage counters and over-budget assertions are reusable; define budget breach/effect semantics and durable acceptance.',
72:'Workflow restart tests are bindings; explicit human pause/resume/authorized-decision acceptance definition is still needed.',
77:'Bound tests include API envelopes; the bound advanced unit file has no Bayesian/do-calculus class. Define numerical oracle and tolerance.',
78:'PageRank normalization/rank order and deterministic SIR oracles exist; reuse exact mathematical cases, define metric/version/artifact contract.',
79:'Bound tests include API envelopes; the bound advanced unit file has no EVT class. Define tail-risk numerical oracle and tolerance.',
80:'Bound tests include API envelopes; the bound advanced unit file has no HMM class. Define regime-model numerical oracle and tolerance.',
81:'Bound tests include API envelopes; the bound advanced unit file has no information-theory class. Define numerical oracle and tolerance.',
82:'Granger result shape/pair count assertions exist; define statistical validity and VAR numerical comparison cases.',
83:'Copula probability range [0,1] is asserted; bounded output does not establish calibration. Define numerical fit/tail-probability acceptance.',
84:'Coordination-game oracle requires two exact pure equilibria; reuse exact game fixtures, define numerical/equilibrium coverage contract.',
85:'Evidence confidence is aliased to extraction defenses. Effective flag/persistence tests exist; reconcile gate identity before defining confidence metrics.',
92:'HTTP profile/readiness contract assertions exist; define request/response, error, streaming and inference conformance evaluation.',
93:'Readiness persistence and actual probe-contract assertions exist; define success/failure evidence from explicitly configured real models.',
95:'Configuration/redaction/readiness assertions exist; define tenant overlay/audit/restart conformance evaluation.',
101:'Scoped Graphiti CRUD/episode proof assertions exist; define real SDK+store restart/recall evaluation with explicit local providers.',
102:'Scoped Mem0 CRUD and no-cloud-default assertions exist; define real SDK+store restart/recall evaluation with explicit local providers.',
103:'Session scope/expiry/backend assertions exist; define adapter parity and restart evaluation, not retrieval scores.',
105:'Pruning/summary/tenant-boundary assertions exist; define retention and forgetting quality. Handwritten passing retrieval gate fixture is not measured memory evidence.',
106:'Memory scope/store boundary bindings exist; define selective-forgetting retention/deletion/archive evaluation.',
108:'Provider selection and search contract assertions exist; define result/provenance/security evaluation and real search query corpus.',
109:'Safe URL/result parsing/tenant assertions exist; define real SearXNG result-quality and provider conformance evaluation.',
110:'Brave parsing/retry/credential assertions exist; define real search quality and provider conformance evaluation.',
111:'Exa search/content/URL assertions exist; define real search/content quality and provider conformance evaluation.',
113:'URL security/fetch assertions exist; define extraction completeness, redirect, browser and delivery acceptance.',
116:'WebSocket URL/cursor/feed assertions exist; define live or synthetic-server stream completeness/retry/restart evaluation.',
117:'Real endpoint schema/price-unit oracle exists; reuse exact contract fixtures, define data-freshness/retry/persistence evaluation.',
123:'Bound Studio test begins with feedback/deferred persistence; define complete browser query/SSE/evidence/history acceptance.',
125:'CLI parsing/status/exit/redaction assertions exist; define executable governance conformance per command.',
145:'Local HTTP collector/SDK delivery and redaction assertions exist; define real Langfuse delivery/retry acceptance.',
147:'Feedback repository/CLI persistence, isolation and rating assertions exist; define all-interface/restart acceptance.',
148:'Tenant/session request limits and 429 headers are tested; reuse configured limit invariants, define durable/concurrent enforcement acceptance.',
151:'Crash/resume/retry job assertions exist; define recovered state and no-repeated-effect evaluation on real persistence.',
152:'Temporal is aliased to general DAG plans. Temporal idempotency/effect-intent oracles exist; distinct integration contract and budgets need definition.',
156:'Config audit/reset validation bindings exist; define durable tenant override/reset conformance evaluation.',
166:'Recompute/debounce oracle uses 300 s and exact graph changes; 300 s is a debounce setting, not a runtime latency SLO.',
}

# Prefer a feature-specific oracle over the first alphabetic registry test binding.
anchors = {
12:('tests/test_multi_stage_rerank.py',118),24:('tests/test_semantic_boundary_planner.py',281),
27:('tests/test_ocr_backends.py',119),28:('tests/test_p6_multimodal_agentic.py',643),
35:('tests/test_ocr_backends.py',119),40:('tests/test_pdf_ocr_threshold.py',119),
45:('tests/test_write_queue.py',76),50:('tests/test_graph_fact_promotion.py',201),
51:('tests/test_graph_fact_promotion.py',319),63:('tests/test_analytics_advanced.py',54),
70:('tests/test_runtime_budgets.py',107),77:('dashboard/backend/tests/test_analytics_api.py',237),
78:('tests/test_network_analytics.py',131),79:('dashboard/backend/tests/test_analytics_api.py',237),
80:('dashboard/backend/tests/test_analytics_api.py',237),81:('dashboard/backend/tests/test_analytics_api.py',237),
82:('tests/test_analytics_advanced.py',33),83:('tests/test_analytics_advanced.py',129),
84:('tests/test_analytics_advanced.py',168),85:('dashboard/backend/tests/test_analytics_api.py',287),
92:('dashboard/backend/tests/test_llm_provider_profiles_api.py',2044),
93:('dashboard/backend/tests/test_llm_provider_profiles_api.py',1088),
101:('tests/test_graphiti_memory.py',136),102:('tests/test_mem0_memory.py',125),
103:('tests/test_session_backends.py',1),105:('tests/test_memory_compression.py',88),
117:('tests/test_prediction_markets.py',420),145:('tests/test_langfuse_export.py',221),
147:('tests/test_feedback_service_cli.py',95),151:('tests/test_workflow_jobs.py',517),
152:('tests/test_temporal_workflows.py',224),156:('tests/test_runtime_config_audit.py',1),
166:('tests/test_network_analytics.py',266),
}

def link(path, line=1, label=None):
    return f'[{label or str(path)+":"+str(line)}]({ROOT / path}:{line})'

def first_test(path):
    tree = ast.parse((ROOT / path).read_text())
    candidates = sorted(n.lineno for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name.startswith('test'))
    return candidates[0] if candidates else 1

rows=[]
for row in snapshot['rows']:
    r=dict(row)
    fid=r['feature_id']
    assert fid in notes
    r['ledger_name']=features[fid]['name']
    r['ledger_capability_id']=features[fid]['capability_id']
    r['scope_alias_source']=f'{C}:{alias_lines[fid]}' if fid in alias_lines else None
    r['classification']=(
        'scope_alias_needs_review' if fid in alias_lines else
        'reuse_runtime_retrieval_metric_and_trace' if fid in runtime_ready else
        'reuse_retrieval_metric_needs_trace_and_cases' if fid in retrieval_adapter else
        'reuse_fixture_oracle_needs_formal_contract' if fid in fixture_oracles else
        'define_task_specific_metric_contract'
    )
    owner=r['metadata'].get('eval_gate_evidence_source')
    path=owner if owner and (ROOT/owner).is_file() else r['test_paths'][0]
    path,line=anchors.get(fid,(path,first_test(path)))
    if line==1: line=first_test(path)
    r['existing_behavior_source']={'path':path,'line':line,'scope':'Source inspection only; no test execution or interface acceptance claimed.'}
    r['assessment']=notes[fid]
    r['metric_contract_sources']=[f'{R}:31',f'{R}:133',f'{R}:242'] if fid in runtime_ready|retrieval_adapter else []
    r['acceptance_status']='pending; no evidence attached or gate persisted by this inventory'
    rows.append(r)

counts=Counter(r['classification'] for r in rows)
assert len(rows)==72 and len({r['feature_id'] for r in rows})==72
source_paths={C,R,H,P,CFG,'docs/FEATURE_LEDGER.md','src/triple_hybrid_rag/evaluation/feature_acceptance.py'}
source_paths.update(r['existing_behavior_source']['path'] for r in rows)
payload={
    'captured_at':datetime.now(UTC).isoformat(),
    'registry_snapshot_captured_at':snapshot['captured_at'],
    'registry_snapshot_sha256':snapshot['source_sha256'],
    'scope':'Read-only source inventory; output restricted to this evidence directory; no new acceptance thresholds or promotions.',
    'counts':{'ids':72,'explicit_capability_budgets':31,'ledger_default_budgets':41,'explicit_budgets_with_scope_alias':10,'classification':dict(counts)},
    'rows':rows,
    'source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sorted(source_paths)},
}
(OUT/'inventory.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n')

lines=[
'# Inventory of 72 missing feature metric contracts',
'',
f'Captured {payload["captured_at"]}. The registry snapshot was captured {snapshot["captured_at"]}. Source SHA-256 values are in `inventory.json`; line references describe this snapshot, before any later source freeze fixes.',
'',
'All 72 IDs declare a gate but have no per-feature required_metrics/threshold_version/metric_thresholds contract. This is a formal acceptance gap, not evidence that the feature is unimplemented. No runtime, matrix, ledger, service, provider, database, gate or feature flag was changed. Existing tests were inspected, not rerun. Test paths and assertions below are source bindings, not proof that every declared interface worked.',
'',
'Counts: 31 explicit capability budgets; 41 generated ledger defaults. Ten of the 31 explicit budgets belong to registry aliases whose scope differs from the ledger feature. Five IDs already have both retrieval metrics and a default feature-specific runtime trace validator; five more can reuse retrieval metrics after adding feature-specific exercise proof; four have useful explicit mathematical/fixture oracles; the remaining 48 comprise 10 alias-scope reviews and 38 task-specific metric definitions. Every row still needs a formally bound contract and actual acceptance artifacts.',
'',
'## Existing numeric contracts and their limits',
'',
f'- Retrieval evaluator: ndcg >= 1.0, mrr >= 1.0, recall >= 1.0; controlled degradation must lower at least one metric by more than 2% relative. p95 latency is only checked when explicitly configured: {link(R,31)}, {link(R,138)}, {link(R,276)}. These values are the existing retrieval contract, not a justified universal target for real inference. Reuse only with an explicitly judged corpus/baseline for which these targets are appropriate; otherwise define and version the actual task/corpus contract. Only IDs 8, 9, 16, 17, 18 have default feature-specific exercise validators: {link(R,242)}. MetricsCalculator is retrieval-oriented, not an analytics, ingestion or durability evaluator.',
f'- Explicit capability budgets are listed per row. They contain max_latency_ms, max_provider_calls and qualitative cost_tier: {link(C,136)}. The registry does not define whether these are incremental feature cost or whole-query cost, nor convert max_latency_ms into a p95 contract. The runtime evaluator does not automatically read them. Preserve the numeric values while defining scope and measurement; do not silently reinterpret them. BudgetUsage already exposes llm_calls, api_calls, embedding_tokens and latency_ms: {link(P,416)}.',
f'- Generic ledger budget is 500 ms, cost_tier=ledger, max_provider_calls=0 for every ledger-derived capability: {link(C,3535)}, {link(C,3550)}. It is a generated default, not measured local performance or a usable universal provider SLO.',
f'- Configured operational enforcement defaults include 120 total candidates, 50 per route, 40 rerank candidates, graph depth 2 / paths 25, 5 agent steps, provider timeout 2500 ms, 5 web results, workflow concurrency 1, estimated cost 0.05, 8192 embedding tokens, 2 LLM calls, 8 API calls and latency 5000 ms: {link(CFG,1003)}. These are configurable runtime ceilings, not per-feature quality acceptance. A unit test configuring 250 ms / cost 0.005 does not replace these defaults: {link("tests/test_runtime_budgets.py",90)}.',
f'- Deterministic smoke uses citation precision 1.0, faithfulness 1.0, abstention 0, p95 <= 50 ms, cost <= 0 and security regressions 0: {link(H,78)}. Several smoke sections are hardcoded pass/count values: {link(H,1027)}. None may serve as real OCR, generation, agent or provider evaluation. The lexical fixture has thresholds 0.5/0.6/0.7, but tests also require exact equality to its synthetic baseline: {link("tests/fixtures/retrieval_corpus/eval_corpus.py",13)}, {link("tests/fixtures/retrieval_corpus/eval_corpus.py",90)}. Do not weaken canonical gates to those fixture cutoffs.',
f'- Useful task-specific oracles already present: semantic boundary quality approximately 1.0 on four listed queries and greater than fixed-window quality ({link("tests/test_semantic_boundary_planner.py",281)}); normalized PageRank and exact path ordering ({link("tests/test_network_analytics.py",131)}); two pure equilibria for a particular coordination game ({link("tests/test_analytics_advanced.py",168)}). Reuse the cases and assertions as cases, then explicitly define a metric/version for their aggregation.',
f'- Decision parameters are not evaluation thresholds: OCR quality cutoff 0.7 and PDF fallback cutoff 20 characters ({link(CFG,2023)}); dedup Jaccard 0.82 / cosine 0.90 ({link("src/triple_hybrid_rag/ingestion/dedup.py",135)}); centrality debounce 300 s ({link("tests/test_network_analytics.py",419)}). Brier guardrail 0.20 measures deviation from an agent mean, not an absolute calibration acceptance ceiling ({link("src/triple_hybrid_rag/evaluation/brier_calibration.py",175)}; ID 86 is outside these 72).',
'',
'## Actual gate implementation defects, separate from missing evidence',
'',
f'The public resolver enforces retrieval_quality.v1 and exact canonical retrieval thresholds across gate dimensions: {link(C,6952)}. A task-specific latency maximum, zero-security-regression metric, or analytics error tolerance cannot obtain correct semantics merely by changing metadata. The unknown-metric fallback accepts any positive value rather than a declared min/max: {link(C,7041)}. Domain-specific contracts need an explicit code-owned metric schema/version and comparator, with compatibility preserved for the existing retrieval contract.',
'',
f'The gate also trusts metadata to choose required metric names. An empty list passes all(...) at {link(C,6947)} and the empty metric validator at {link(C,7018)}. `reproduce_empty_gate_metrics.py` calls the public resolve_capability against the real registry entry research.memory_compression (requires_eval_gate=True). Results in `reproduce_empty_gate_metrics.json`: empty names plus metrics={{pass:true}} => enabled; unrelated metric 0.1 => enabled; canonical names with values missing => rejected; canonical complete values => enabled. This is a demonstrated false gate acceptance by the public resolver, not only a private helper. Inputs are deliberately synthetic and no gate is persisted. The minimal repair should require the complete code-owned canonical metric set and reject empty/subset/unknown name selection; it must not allow metadata to choose a weaker contract.',
'',
'The feature-acceptance evaluator separately requires nonempty declared metrics and matching versions/thresholds for gated records; that guard does not repair the public runtime resolver. Formal per-feature acceptance and runtime promotion are separate decisions.',
'',
'## Per-ID inventory',
'',
'Budget column: milliseconds / provider-call ceiling / cost tier. `ledger default` means no task-specific numeric budget was found in the bound registry entry. `alias` means the explicit value belongs to a different named scope and must be reconciled first. The behavior source is an inspection anchor, not an assertion of executed acceptance.',
'',
'| ID and ledger feature | Capability / gate | Existing budget source | Existing metric / behavior source | Reuse decision and remaining definition |',
'|---|---|---|---|---|',
]
for r in rows:
    fid=r['feature_id']; b=r['budget']; origin=r['budget_origin']; evidence=r['existing_behavior_source']
    budget=f'{b["max_latency_ms"]} ms / {b["max_provider_calls"]} calls / {b["cost_tier"]}; '+link(C,origin['budget_line'],'C:'+str(origin['budget_line']))
    if r['budget_is_ledger_default']: budget='ledger default; '+link(C,3550,'C:3550')
    if fid in alias_lines: budget+='; alias '+link(C,alias_lines[fid],'C:'+str(alias_lines[fid]))
    evidence_text=link(evidence['path'],evidence['line'])
    if fid in runtime_ready|retrieval_adapter: evidence_text+='; '+link(R,31,'runtime metrics:31')
    lines.append(f'| {fid} {r["ledger_name"]} | `{r["capability_id"]}`<br>`{r["gate_id"]}` | {budget} | {evidence_text} | {r["assessment"]} |')
lines.extend([
'',
'## Feasible follow-on batches after current native verification',
'',
'1. Repair the public gate metric-name bypass with regression controls, then verify canonical retrieval gates still accept complete valid metrics and reject missing, non-finite, boolean, unknown and partial sets. This is an implementation fix; do not promote any feature as part of the repair.',
'2. IDs 8/9/16/17/18: reuse the existing runtime metric calculator and feature trace checks against explicitly judged cases, candidate flags/configuration and a controlled degraded branch. Existing capability limits are respectively 700/900/300/400/250 ms and 1/1/0/0/0 provider calls. Define measurement scope before mapping these to acceptance maxima. Gather all mandatory interface, tenant, flag and dependency cases, with real provider evidence where required. The original 1.0 quality defaults must be supported by the chosen corpus, not assumed to describe production inference.',
'3. IDs 5/10/11/12/19: add feature-specific exercise/call/cache/stage proof while reusing retrieval metric calculation. IDs 24/78/84/166 can reuse existing deterministic oracle cases; version a task-specific metric contract before attaching evidence. Mathematical invariants and correctness cases are feasible locally without live providers, but their persistence/interface coverage is separate.',
'4. Reconcile the 10 scope-divergent aliases before borrowing their budgets or gate names. For other local contracts, define domain metrics from exact expected behavior: provenance, temporal queries, registry schema validation, job resume/effect handling, session/config/feedback/rate-limit conformance. Do not use a generic pass-rate=1 shortcut that discards the individual required cases.',
'5. Separate optional integration validation: real PuppyGraph/Neo4j, OCR/model runtimes, Graphiti/Mem0 stores, search services/credentials, browser fetching, Temporal worker/service and Langfuse ingestion require their explicitly configured dependencies. A missing metric definition can be fixed locally; actual external-service evidence remains pending until available and executed.',
'',
'## Completion accounting',
'',
'The wider baseline is 166 IDs: 92 nongated without numeric metric requirements, these 72 gated without a complete metric contract, and 2 with an explicit existing retrieval metric contract (135/136). Non-gated does not mean accepted: every required interface and conditional case still needs a context-bound artifact. This inventory neither attaches acceptance evidence nor changes those counts/statuses. It does not conclude whether uninspected optional integrations are implemented. The definite implementation bug here is the reproduced public gate bypass; missing definitions, missing bound artifacts, and unavailable service/credentials are distinct blockers.',
])
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({'report':str(OUT/'REPORT.md'),'rows':len(rows),'counts':dict(counts),'lines':len(lines)},indent=2))

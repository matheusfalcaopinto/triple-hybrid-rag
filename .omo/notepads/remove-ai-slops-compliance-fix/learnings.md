# Learnings


## 2026-06-06 23:48 UTC
- Config insertion pattern: keep new RAGConfig fields inside the existing themed blocks in src/triple_hybrid_rag/config.py, especially FEATURE FLAGS (lines 242-479) and provider/LLM blocks (lines 117-139, 1082-1107).
- Exact validator/naming guardrails: model_config sets env_file=.env, extra=ignore, case_sensitive=False, and only rag_entity_types / rag_graph_backend currently have validators (lines 27-33, 510-526). Preserve snake_case field names and add defaults for every new field.
- Env.example pattern: mirror every added field as UPPER_SNAKE_CASE in the matching thematic sections, mainly FEATURE FLAGS (lines 102-124), provider selection (lines 41-49), and provider secrets/local VRAG (lines 311-324).
- Risk for RAGConfig(_env_file=None) assertions: any required/no-default field, validator that changes the default value shape, or missing env mirror can break the inventory assertion command in the plan.
- Provider caveat: provider availability checks consult CONFIG_ENV_FIELD_MAP via src/triple_hybrid_rag/providers.py:3198-3213, so any new env-backed provider field should be checked for downstream availability logic.


## 2026-06-06 23:49 UTC
### Enhanced analytics (Task 2)
- /mnt/nvme1tb/repos/triple-hybrid-rag/tests/test_analytics_enhanced.py:9-17, 25-38, 46-126, 145-218, 223-362 - contracts for GeneralizedParetoDistribution, RegimeDetector, AgentDisagreement, and wrappers run_enhanced_evt_tail_risk / run_enhanced_regime_detection / run_enhanced_information_metrics.
- /mnt/nvme1tb/repos/triple-hybrid-rag/src/triple_hybrid_rag/analytics/evt.py:24-220, 167-201, 204-220 - reusable EVT core: EVTTailRiskConfig, GPDFit, EVTTailRiskResult, fit_gpd, analyze_tail_risk, run_evt_tail_risk.
- /mnt/nvme1tb/repos/triple-hybrid-rag/src/triple_hybrid_rag/analytics/hmm.py:24-177, 180-284 - reusable HMM core: RegimeDetectionConfig, RegimeDetectionResult, detect_regimes, run_regime_detection.
- /mnt/nvme1tb/repos/triple-hybrid-rag/src/triple_hybrid_rag/analytics/information_theory.py:21-156, 159-311 - reusable information-theory core: InformationTheoryConfig, InformationTheoryResult, analyze_information_metrics, run_information_metrics, entropy/MI/KL helpers.
- Disabled/result keys: EVT record model=enhanced_peaks_over_threshold_gpd, return_levels, black_swan_probability, tail_var_95, external_services_used=False (/tests/test_analytics_enhanced.py:107-112); HMM record model=enhanced_hmm_baum_welch_viterbi, transition_matrix, forward_probabilities, smoothed_probabilities, external_services_used=False (/tests/test_analytics_enhanced.py:188-193); info record model=enhanced_agent_disagreement_information_theory, entropies, pairwise_kl_divergence, pairwise_jensen_shannon, mean_pairwise_disagreement, external_services_used=False (/tests/test_analytics_enhanced.py:310-316).
- Risk: wrappers must be added without breaking the existing deterministic lower-level APIs; exact record field names are contract surface and likely need façade classes, not import-only aliases.

### Advanced analytics (Task 3)
- /mnt/nvme1tb/repos/triple-hybrid-rag/tests/test_analytics_advanced.py:8-15, 23-74, 82-145, 155-312 - contracts for GrangerCausalityAnalyzer, CopulaModels, NashEquilibrium, NetworkCentrality and their disabled/enabled outputs.
- /mnt/nvme1tb/repos/triple-hybrid-rag/src/triple_hybrid_rag/analytics/time_series.py:25-327, 330-459 - reusable VAR/Granger core: TimeSeriesAnalysisConfig, VARModelFit, GrangerCausalityResult, TimeSeriesAnalysisResult, fit_var, granger_causality_test, impulse_response, forecast_var, analyze_time_series, run_time_series_analysis.
- /mnt/nvme1tb/repos/triple-hybrid-rag/src/triple_hybrid_rag/analytics/copula.py:58-184, 187-368, 371-518 - reusable copula core: CopulaAnalysisConfig, CopulaFit, RollingDependenceRecord, CopulaAnalysisResult, analyze_copula, run_copula_analysis, fit_copula, joint-tail helpers, rolling dependence helpers.
- /mnt/nvme1tb/repos/triple-hybrid-rag/src/triple_hybrid_rag/analytics/game_theory.py:28-168, 170-448 - reusable game-theory core: StrategyProfile, GameTheoryConfig, GameTheoryResult, run_game_theory, support-enumeration fallback.
- /mnt/nvme1tb/repos/triple-hybrid-rag/src/triple_hybrid_rag/analytics/network_analytics.py:31-245, 248-317, 320-453 - reusable graph/SIR core: NetworkGraph, NetworkCentralityResult, SIRSimulationConfig, SIRSimulationResult, NetworkAnalyticsResult, compute_centrality, simulate_sir, run_network_analytics.
- Disabled-mode shape: GrangerCausalityAnalyzer.analyze()/validate_temporal_edges() -> {status:"degraded", empty:True} or {status:"degraded"} (/tests/test_analytics_advanced.py:26-33, 48-75); CopulaModels methods -> {status:"degraded"} (/tests/test_analytics_advanced.py:85-94); NashEquilibrium methods -> {status:"degraded"} (/tests/test_analytics_advanced.py:158-164); NetworkCentrality methods -> {} for betweenness/eigenvector/pagerank and {status:"degraded"} for sir_contagion/compute_all_centrality/run_full_analysis (/tests/test_analytics_advanced.py:229-238).
- Enabled-mode keys: Granger result engine/granger_results/validated_edges/total_pairs_tested=/2 (/tests/test_analytics_advanced.py:41-46); Copula fit keys family + joint_tail_probability, or family + joint_tail_probability + empirical_probability/time_varying_dependence model/rolling_dependence/global_kendall_tau (/tests/test_analytics_advanced.py:102-147); Nash pure_nash_equilibria, pure_equilibria_count, pure_equilibria, best_response_analysis row_best_responses/col_best_responses, to_record equilibria + pure_equilibria_analysis (/tests/test_analytics_advanced.py:171-204); NetworkCentrality enabled outputs lengths/sums plus sir model=sir and trajectory (/tests/test_analytics_advanced.py:240-312).
- Risk: exact degraded dict shapes and optional-dependency fallback behavior (SciPy/nashpy) are easy to drift; keep lazy imports inside methods and preserve no-eager-import package behavior.

### Bayesian do-calculus (Task 4)
- /mnt/nvme1tb/repos/triple-hybrid-rag/tests/test_bayesian_do_calculus.py:5-12, 92-303 - contracts for BayesianDoCalculus, DoCalculusResult, ConfounderIdentificationResult, CounterfactualQueryResult and all numeric validation paths.
- /mnt/nvme1tb/repos/triple-hybrid-rag/src/triple_hybrid_rag/analytics/bayesian.py:22-193 - reusable result/core types: BayesianNode, BayesianInferenceResult, BackDoorCriterionResult, CausalAnalysisResult.
- /mnt/nvme1tb/repos/triple-hybrid-rag/src/triple_hybrid_rag/analytics/bayesian.py:196-518 - reusable network/inference core: BayesianNetwork, infer_distribution, check_backdoor_criterion, run_causal_analysis, counterfactual_distribution, check_backdoor_criterion wrapper.
- /mnt/nvme1tb/repos/triple-hybrid-rag/src/triple_hybrid_rag/analytics/bayesian.py:559-683 - validation/enumeration helpers for DAG sort, CPT normalization, evidence/intervention filtering, parent-key parsing, probability rounding.
- Exact expectations: chain do(B=0)-> causal_effect["1"]==0.1 and observational_distribution["1"]>0.1; do(B=1)->0.6; chain confounders==[] and d_separated is False; chain counterfactual factual_distribution["1"]==0.5 and counterfactual_distribution["1"]==0.1; fork confounders contains A and backdoor_paths non-empty; fork do(A=0)->0.2; collider confounders==[] and d_separated is True; collider do(A=1)->0.65; unknown/same-variable cases raise ValueError (/tests/test_bayesian_do_calculus.py:92-289).
- Risk: do-calculus semantics are numerically exact and the new façade/result types must preserve existing BayesianNetwork/BayesianNode behavior; this is a likely Oracle-consult point if there is any ambiguity about counterfactual/back-door mapping.

### Exports (Task 5)
- /mnt/nvme1tb/repos/triple-hybrid-rag/src/triple_hybrid_rag/analytics/__init__.py:5-101 - current import surface uses lazy import_module for hmm/information_theory/time_series and direct imports for evt/copula/game_theory/network_analytics/bayesian.
- /mnt/nvme1tb/repos/triple-hybrid-rag/src/triple_hybrid_rag/analytics/__init__.py:103-183 - current __all__ export list; Task 5 should extend this surface for the new public wrappers without making package import eagerly pull optional heavy deps.
- Risk: keep package import lightweight; do not move optional imports (notably nashpy/SciPy) to module top-level if export stabilization adds new names.

"""Dependency-light analytics engines."""

from importlib import import_module

from triple_hybrid_rag.analytics.bayesian import (
    BackDoorCriterionResult,
    BayesianDoCalculus,
    BayesianInferenceResult,
    BayesianNetwork,
    BayesianNode,
    CausalAnalysisResult,
    ConfounderIdentificationResult,
    CounterfactualQueryResult,
    DoCalculusResult,
    check_backdoor_criterion,
    counterfactual_distribution,
    run_causal_analysis,
)
from triple_hybrid_rag.analytics.copula import (
    DEFAULT_COPULA_FAMILY,
    DEFAULT_ROLLING_WINDOW,
    DEFAULT_TAIL_QUANTILE,
    DEFAULT_TAIL_SIDE,
    SUPPORTED_COPULA_FAMILIES,
    CopulaAnalysisConfig,
    CopulaAnalysisResult,
    CopulaFit,
    CopulaModels,
    RollingDependenceRecord,
    analyze_copula,
    copula_joint_tail_probability,
    empirical_joint_tail_probability,
    empirical_pseudo_observations,
    fit_copula,
    kendall_tau,
    pearson_correlation,
    rolling_dependence,
    run_copula_analysis,
)
from triple_hybrid_rag.analytics.evt import (
    DEFAULT_MIN_EXCEEDANCES,
    DEFAULT_RETURN_PERIODS,
    EVTTailRiskConfig,
    EVTTailRiskResult,
    GeneralizedParetoDistribution,
    GPDFit,
    analyze_tail_risk,
    fit_gpd,
    run_enhanced_evt_tail_risk,
    run_evt_tail_risk,
)
from triple_hybrid_rag.analytics.game_theory import (
    GameTheoryConfig,
    GameTheoryResult,
    NashEquilibrium,
    StrategyProfile,
    run_game_theory,
)
from triple_hybrid_rag.analytics.monte_carlo import (
    DEFAULT_MONTE_CARLO_PATHS,
    MonteCarloSimulationConfig,
    MonteCarloSimulationResult,
    run_monte_carlo,
)
from triple_hybrid_rag.analytics.monte_carlo_enhanced import (
    ConfidenceIntervals,
    ConvergenceDiagnostics,
    MonteCarloEnhanced,
    MonteCarloEnhancedConfig,
    MonteCarloEnhancedResult,
    run_monte_carlo_enhanced,
)
from triple_hybrid_rag.analytics.network_analytics import (
    DynamicCentralityManager,
    GraphEventType,
    NetworkAnalyticsResult,
    NetworkCentrality,
    NetworkCentralityResult,
    NetworkGraph,
    SIRSimulationConfig,
    SIRSimulationResult,
    compute_centrality,
    run_network_analytics,
    simulate_sir,
)
from triple_hybrid_rag.analytics.repository import (
    ANALYTICS_STATUS_COMPLETED,
    ANALYTICS_STATUS_FAILED,
    ANALYTICS_STATUS_PENDING,
    ANALYTICS_STATUS_RUNNING,
    AnalyticsRunRecord,
    AnalyticsRunRepository,
)

_hmm_module = import_module("triple_hybrid_rag.analytics.hmm")
DEFAULT_STAY_PROBABILITY = _hmm_module.DEFAULT_STAY_PROBABILITY
REGIME_NAMES = _hmm_module.REGIME_NAMES
RegimeDetectionConfig = _hmm_module.RegimeDetectionConfig
RegimeDetectionResult = _hmm_module.RegimeDetectionResult
RegimeSegment = _hmm_module.RegimeSegment
RegimeDetector = _hmm_module.RegimeDetector
detect_regimes = _hmm_module.detect_regimes
run_enhanced_regime_detection = _hmm_module.run_enhanced_regime_detection
run_regime_detection = _hmm_module.run_regime_detection

_information_theory_module = import_module("triple_hybrid_rag.analytics.information_theory")
InformationTheoryConfig = _information_theory_module.InformationTheoryConfig
AgentDisagreement = _information_theory_module.AgentDisagreement
InformationTheoryResult = _information_theory_module.InformationTheoryResult
analyze_information_metrics = _information_theory_module.analyze_information_metrics
empirical_distribution = _information_theory_module.empirical_distribution
empirical_joint_distribution = _information_theory_module.empirical_joint_distribution
kl_divergence = _information_theory_module.kl_divergence
mutual_information = _information_theory_module.mutual_information
run_enhanced_information_metrics = _information_theory_module.run_enhanced_information_metrics
run_information_metrics = _information_theory_module.run_information_metrics
shannon_entropy = _information_theory_module.shannon_entropy

_time_series_module = import_module("triple_hybrid_rag.analytics.time_series")
DEFAULT_FORECAST_STEPS = _time_series_module.DEFAULT_FORECAST_STEPS
DEFAULT_IMPULSE_STEPS = _time_series_module.DEFAULT_IMPULSE_STEPS
DEFAULT_VAR_LAG_ORDER = _time_series_module.DEFAULT_VAR_LAG_ORDER
GrangerCausalityAnalyzer = _time_series_module.GrangerCausalityAnalyzer
GrangerCausalityResult = _time_series_module.GrangerCausalityResult
TimeSeriesAnalysisConfig = _time_series_module.TimeSeriesAnalysisConfig
TimeSeriesAnalysisResult = _time_series_module.TimeSeriesAnalysisResult
VARModelFit = _time_series_module.VARModelFit
analyze_time_series = _time_series_module.analyze_time_series
fit_var = _time_series_module.fit_var
forecast_var = _time_series_module.forecast_var
granger_causality_test = _time_series_module.granger_causality_test
impulse_response = _time_series_module.impulse_response
run_time_series_analysis = _time_series_module.run_time_series_analysis

__all__ = [
    "AgentDisagreement",
    "ANALYTICS_STATUS_COMPLETED",
    "ANALYTICS_STATUS_FAILED",
    "ANALYTICS_STATUS_PENDING",
    "ANALYTICS_STATUS_RUNNING",
    "AnalyticsRunRecord",
    "AnalyticsRunRepository",
    "BayesianDoCalculus",
    "BayesianInferenceResult",
    "BayesianNetwork",
    "BayesianNode",
    "BackDoorCriterionResult",
    "CausalAnalysisResult",
    "ConfidenceIntervals",
    "ConfounderIdentificationResult",
    "ConvergenceDiagnostics",
    "CopulaAnalysisConfig",
    "CopulaAnalysisResult",
    "CopulaFit",
    "CopulaModels",
    "DEFAULT_COPULA_FAMILY",
    "DEFAULT_MIN_EXCEEDANCES",
    "DEFAULT_FORECAST_STEPS",
    "DEFAULT_IMPULSE_STEPS",
    "DEFAULT_MONTE_CARLO_PATHS",
    "DEFAULT_RETURN_PERIODS",
    "DEFAULT_ROLLING_WINDOW",
    "DEFAULT_STAY_PROBABILITY",
    "DEFAULT_TAIL_QUANTILE",
    "DEFAULT_TAIL_SIDE",
    "DEFAULT_VAR_LAG_ORDER",
    "DoCalculusResult",
    "DynamicCentralityManager",
    "EVTTailRiskConfig",
    "EVTTailRiskResult",
    "GPDFit",
    "GameTheoryResult",
    "GeneralizedParetoDistribution",
    "GraphEventType",
    "GameTheoryConfig",
    "GrangerCausalityAnalyzer",
    "GrangerCausalityResult",
    "InformationTheoryConfig",
    "InformationTheoryResult",
    "MonteCarloEnhanced",
    "MonteCarloEnhancedConfig",
    "MonteCarloEnhancedResult",
    "MonteCarloSimulationConfig",
    "MonteCarloSimulationResult",
    "NashEquilibrium",
    "NetworkAnalyticsResult",
    "NetworkCentrality",
    "NetworkCentralityResult",
    "NetworkGraph",
    "REGIME_NAMES",
    "RegimeDetectionConfig",
    "RegimeDetector",
    "RegimeDetectionResult",
    "RegimeSegment",
    "RollingDependenceRecord",
    "SIRSimulationConfig",
    "SIRSimulationResult",
    "CounterfactualQueryResult",
    "SUPPORTED_COPULA_FAMILIES",
    "TimeSeriesAnalysisConfig",
    "TimeSeriesAnalysisResult",
    "VARModelFit",
    "analyze_copula",
    "analyze_time_series",
    "analyze_tail_risk",
    "analyze_information_metrics",
    "check_backdoor_criterion",
    "compute_centrality",
    "copula_joint_tail_probability",
    "counterfactual_distribution",
    "detect_regimes",
    "empirical_distribution",
    "empirical_joint_tail_probability",
    "empirical_joint_distribution",
    "empirical_pseudo_observations",
    "fit_copula",
    "fit_gpd",
    "fit_var",
    "forecast_var",
    "granger_causality_test",
    "impulse_response",
    "kendall_tau",
    "kl_divergence",
    "mutual_information",
    "pearson_correlation",
    "run_causal_analysis",
    "rolling_dependence",
    "run_copula_analysis",
    "run_enhanced_evt_tail_risk",
    "run_evt_tail_risk",
    "run_enhanced_information_metrics",
    "run_enhanced_regime_detection",
    "run_game_theory",
    "run_information_metrics",
    "run_monte_carlo",
    "run_monte_carlo_enhanced",
    "run_network_analytics",
    "run_regime_detection",
    "run_time_series_analysis",
    "simulate_sir",
    "shannon_entropy",
    "StrategyProfile",
]

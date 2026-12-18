"""
eval_core
---------
Modular Python custom metrics engine for evaluating LLM outputs.
"""

from .metrics import (
    BaseMetric,
    BertScoreMetric,
    BleuMetric,
    CompositeMetric,
    FunctionMetric,
    LambdaMetric,
    MeteorMetric,
    MetricResult,
    RougeMetric,
    ThresholdMetric,
    calculate_bertscore,
    calculate_bertscore_f1,
    calculate_bleu,
    calculate_meteor,
    calculate_rouge,
    calculate_rouge_f1,
    clamp_score,
    get_ngrams,
    tokenize,
)
from .registry import (
    MetricRegistry,
    get_global_registry,
    register_metric,
    validate_metric_name,
)
from .sandbox import (
    SandboxError,
    compile_metric_from_code,
    validate_metric_code,
)
from .engine import MetricsEngine

__all__ = [
    "BaseMetric",
    "BertScoreMetric",
    "BleuMetric",
    "CompositeMetric",
    "FunctionMetric",
    "LambdaMetric",
    "MeteorMetric",
    "MetricResult",
    "RougeMetric",
    "ThresholdMetric",
    "calculate_bertscore",
    "calculate_bertscore_f1",
    "calculate_bleu",
    "calculate_meteor",
    "calculate_rouge",
    "calculate_rouge_f1",
    "clamp_score",
    "get_ngrams",
    "tokenize",
    "MetricRegistry",
    "get_global_registry",
    "register_metric",
    "validate_metric_name",
    "SandboxError",
    "compile_metric_from_code",
    "validate_metric_code",
    "MetricsEngine",
]

__version__ = "0.3.0"

"""
Eval-Core: Advanced LLM Evaluation Metrics Framework in Python.
Backward-compatible entry point re-exporting from the modular `eval_core` package.
"""

from eval_core import (
    BaseMetric,
    BertScoreMetric,
    BleuMetric,
    CompositeMetric,
    FunctionMetric,
    LambdaMetric,
    MeteorMetric,
    MetricRegistry,
    MetricResult,
    MetricsEngine,
    RougeMetric,
    ThresholdMetric,
    calculate_bertscore,
    calculate_bertscore_f1,
    calculate_bleu,
    calculate_meteor,
    calculate_rouge,
    calculate_rouge_f1,
    get_global_registry,
    get_ngrams,
    register_metric,
    tokenize,
)

# Backwards-compatible alias and registry wrapper
CustomPythonMetric = FunctionMetric
_default_registry = get_global_registry()
METRIC_REGISTRY = {
    name: _default_registry.get(name)
    for name in ("bleu", "rouge1", "rouge2", "rougeL", "meteor", "bertscore")
}
METRIC_REGISTRY["rouge"] = METRIC_REGISTRY["rougeL"]


def register_custom_metric(name: str, metric_or_func) -> None:
    """Register a custom metric instance or callable into the modular registry."""
    registered = _default_registry.register(name, metric_or_func)
    METRIC_REGISTRY[name] = registered


def evaluate_pair(prediction: str, reference: str, metrics=None):
    """Evaluate a single prediction-reference pair against requested metrics."""
    engine = MetricsEngine(_default_registry)
    names = metrics if metrics is not None else ["bleu", "rougeL", "meteor", "bertscore"]
    report = engine.evaluate_samples(
        samples=[{"output": prediction, "reference": reference}],
        metric_names=names,
    )
    return {
        m: report["samples"][0]["scores"][m]["score"]
        for m in names
        if m in report["samples"][0]["scores"]
    }


if __name__ == "__main__":
    ref = "The quick brown fox jumps gracefully over the lazy sleeping dog."
    cand1 = "The fast brown fox jumps swiftly over the sleepy dog."
    cand2 = "A completely unrelated topic about space exploration."

    print("--- Evaluating Candidate 1 (Close Semantic & Lexical Match) ---")
    for k, v in evaluate_pair(cand1, ref).items():
        print(f"  {k.upper()}: {v:.4f}")

    print("\n--- Evaluating Candidate 2 (Unrelated Text) ---")
    for k, v in evaluate_pair(cand2, ref).items():
        print(f"  {k.upper()}: {v:.4f}")

    @register_metric("my_hybrid", description="Weighted BLEU/METEOR/BERTScore blend")
    def my_custom_formula(output: str, reference: str) -> float:
        b = calculate_bleu(output, reference)
        m = calculate_meteor(output, reference)
        bert = calculate_bertscore_f1(output, reference)
        return 0.3 * b + 0.3 * m + 0.4 * bert

    print("\n--- Custom Registered Metric ('my_hybrid') ---")
    print(f"  Cand1: {_default_registry.get('my_hybrid').score(cand1, ref):.4f}")
    print(f"  Cand2: {_default_registry.get('my_hybrid').score(cand2, ref):.4f}")

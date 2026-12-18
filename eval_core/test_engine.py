"""Unit tests for the modular Python custom metrics engine."""

import json
import tempfile
import unittest
from pathlib import Path

from eval_core import (
    BaseMetric,
    MetricRegistry,
    MetricsEngine,
    SandboxError,
    register_metric,
    get_global_registry,
    validate_metric_code,
)


class CustomMetricsEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store_path = str(Path(self.tmpdir.name) / "metrics.json")
        self.registry = MetricRegistry(store_path=self.store_path, load_defaults=True)
        self.engine = MetricsEngine(self.registry)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_builtin_and_default_custom_metrics_loaded(self) -> None:
        names = {m["name"] for m in self.registry.list_metrics()}
        for expected in ("bleu", "rouge1", "rouge2", "rougeL", "meteor", "bertscore", "semantic_lexical_hybrid", "keyword_coverage", "conciseness_ratio"):
            self.assertIn(expected, names)

    def test_decorator_registration(self) -> None:
        local_reg = MetricRegistry()

        @register_metric("exact_ci", description="Case-insensitive exact match", threshold=1.0, registry=local_reg)
        def exact_ci(output: str, reference: str) -> float:
            return 1.0 if output.strip().lower() == reference.strip().lower() else 0.0

        self.assertTrue(local_reg.has("exact_ci"))
        self.assertEqual(local_reg.get("exact_ci").score("Hello", "hello"), 1.0)
        self.assertEqual(local_reg.get("exact_ci").score("Hello", "world"), 0.0)

    def test_register_from_code_function_and_persistence(self) -> None:
        code = """
def custom_metric(output: str, reference: str, context: dict) -> dict:
    keyword = context.get("must_include", "")
    hit = 1.0 if keyword.lower() in output.lower() else 0.0
    return {"score": hit, "keyword": keyword}
"""
        self.registry.register_from_code(
            name="must_include_check",
            code=code,
            description="Checks required context keyword.",
            tags=["context", "gate"],
            threshold=1.0,
        )
        # Reload registry from disk to verify persistence
        reloaded = MetricRegistry(store_path=self.store_path, load_defaults=False)
        self.assertTrue(reloaded.has("must_include_check"))

        engine = MetricsEngine(reloaded)
        report = engine.evaluate_samples(
            samples=[
                {"output": "Paris is the capital of France.", "reference": "Paris", "context": {"must_include": "Paris"}},
                {"output": "Lyon is a lovely city.", "reference": "Paris", "context": {"must_include": "Paris"}},
            ],
            metric_names=["must_include_check"],
        )
        summary = report["summary"]["must_include_check"]
        self.assertEqual(summary["mean"], 0.5)
        self.assertEqual(summary["pass_rate"], 0.5)

    def test_register_lambda_and_subclass(self) -> None:
        self.registry.register_from_code(
            name="len_diff",
            code="lambda out, ref: round(1.0 - min(1.0, abs(len(out)-len(ref))/max(1, len(ref))), 4)",
            description="Length proximity lambda",
        )
        self.registry.register_from_code(
            name="overlap_cls",
            code="""
class JaccardMetric(BaseMetric):
    description = "Token Jaccard similarity"
    def score(self, output: str, reference: str, context=None) -> float:
        a, b = set(tokenize(output)), set(tokenize(reference))
        return round(len(a & b) / len(a | b), 4) if (a or b) else 1.0
""",
        )
        report = self.engine.evaluate_samples(
            samples=[{"output": "the cat sat", "reference": "the cat sat on mat"}],
            metric_names=["len_diff", "overlap_cls"],
        )
        self.assertGreater(report["summary"]["len_diff"]["mean"], 0.5)
        self.assertEqual(report["summary"]["overlap_cls"]["mean"], 0.6)

    def test_composite_metric(self) -> None:
        comp = self.registry.register_composite(
            name="nlp_blend",
            weights={"bleu": 0.25, "rougeL": 0.25, "meteor": 0.25, "bertscore": 0.25},
        )
        res = comp.evaluate("The quick brown fox jumps over the lazy dog.", "The quick brown fox jumps over the lazy dog.")
        self.assertGreater(res.score, 0.85)
        self.assertIn("components", res.details)

    def test_sandbox_blocks_unsafe_code(self) -> None:
        unsafe_snippets = [
            "import os\ndef f(o, r): return 0.0",
            "from subprocess import run\ndef f(o, r): return 0.0",
            "def f(o, r): return eval('1')",
            "def f(o, r): return open('/etc/passwd').read()",
            "def f(o, r): return ().__class__.__bases__",
            "def f(o, r): return getattr(o, 'upper')()",
        ]
        for snippet in unsafe_snippets:
            check = validate_metric_code(snippet)
            self.assertFalse(check["valid"], f"Expected snippet to be rejected: {snippet}")
            with self.assertRaises(SandboxError):
                self.registry.register_from_code("bad_metric", snippet)

    def test_error_isolation_during_batch(self) -> None:
        self.registry.register_from_code(
            name="div_guard",
            code="def score(o, r): return 1.0 / len(o)",
        )
        report = self.engine.evaluate_samples(
            samples=[
                {"output": "abcd", "reference": "abcd"},
                {"output": "", "reference": "abcd"},
            ],
            metric_names=["div_guard"],
        )
        s = report["summary"]["div_guard"]
        self.assertEqual(s["error_count"], 1)
        self.assertEqual(s["mean"], 0.25)

    def test_cannot_overwrite_or_delete_builtin(self) -> None:
        with self.assertRaises(ValueError):
            self.registry.register_from_code("bleu", "lambda o, r: 1.0")
        with self.assertRaises(ValueError):
            self.registry.unregister("bleu")

    def test_unregister_custom_metric(self) -> None:
        self.registry.register_from_code("temp_metric", "lambda o, r: 0.5")
        self.assertTrue(self.registry.unregister("temp_metric"))
        self.assertFalse(self.registry.has("temp_metric"))
        raw = json.loads(Path(self.store_path).read_text(encoding="utf-8"))
        self.assertFalse(any(m["name"] == "temp_metric" for m in raw))


if __name__ == "__main__":
    unittest.main()

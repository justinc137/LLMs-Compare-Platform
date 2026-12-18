"""
eval_core.engine
----------------
Execution engine that runs registered built-in and custom Python scoring functions
across single pairs, batches, and inline drafts with error isolation, stdout capture,
latency profiling, and aggregate summary statistics.
"""

from __future__ import annotations

import contextlib
import io
import statistics
import time
from typing import Any, Dict, List, Optional

from .metrics import BaseMetric, MetricResult, clamp_score
from .registry import MetricRegistry
from .sandbox import DEFAULT_TIMEOUT_SECONDS, compile_metric_from_code, execution_timeout


class MetricsEngine:
    """Orchestrates safe, profiled execution of modular LLM evaluation metrics."""

    def __init__(self, registry: MetricRegistry):
        self.registry = registry

    def _run_one_metric(
        self,
        metric: BaseMetric,
        output: str,
        reference: str,
        context: Optional[Dict[str, Any]] = None,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    ) -> MetricResult:
        start = time.perf_counter()
        stdout_buf = io.StringIO()
        try:
            with execution_timeout(timeout_seconds), contextlib.redirect_stdout(stdout_buf):
                res = metric.evaluate(output, reference, context=context)
            res.score = clamp_score(res.score)
            res.latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            captured = stdout_buf.getvalue()
            if captured:
                res.details["stdout"] = captured.strip()[:1000]
            return res
        except Exception as exc:
            return MetricResult(
                metric=metric.name,
                score=0.0,
                passed=False if metric.threshold is not None else None,
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=round((time.perf_counter() - start) * 1000.0, 3),
            )

    def evaluate_samples(
        self,
        samples: List[Dict[str, Any]],
        metric_names: Optional[List[str]] = None,
        inline_metric: Optional[Dict[str, Any]] = None,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    ) -> Dict[str, Any]:
        """
        Execute one or more registered metrics (plus optional inline draft metric)
        against a batch of `{id?, output, reference, context?}` samples.
        """
        selected_metrics: List[BaseMetric] = []
        missing: List[str] = []

        if inline_metric and inline_metric.get("code"):
            inline_name = inline_metric.get("name") or "inline_preview"
            metric_obj, compile_stdout = compile_metric_from_code(
                name=inline_name,
                code=inline_metric["code"],
                description=inline_metric.get("description", ""),
                tags=inline_metric.get("tags"),
                threshold=inline_metric.get("threshold"),
                timeout_seconds=timeout_seconds,
            )
            selected_metrics.append(metric_obj)
        else:
            compile_stdout = ""

        for mname in metric_names or []:
            if self.registry.has(mname):
                metric_obj = self.registry.get(mname)
                if all(m.name != metric_obj.name for m in selected_metrics):
                    selected_metrics.append(metric_obj)
            else:
                missing.append(mname)

        if not selected_metrics and not missing:
            for default_name in ("bleu", "rougeL", "meteor", "bertscore"):
                if self.registry.has(default_name):
                    selected_metrics.append(self.registry.get(default_name))

        per_sample: List[Dict[str, Any]] = []
        metric_scores: Dict[str, List[float]] = {m.name: [] for m in selected_metrics}
        metric_latencies: Dict[str, List[float]] = {m.name: [] for m in selected_metrics}
        metric_passes: Dict[str, List[bool]] = {m.name: [] for m in selected_metrics}
        metric_errors: Dict[str, int] = {m.name: 0 for m in selected_metrics}

        total_start = time.perf_counter()

        for idx, sample in enumerate(samples):
            out = str(sample.get("output", ""))
            ref = str(sample.get("reference", ""))
            ctx = sample.get("context") if isinstance(sample.get("context"), dict) else None
            sample_id = sample.get("id", idx + 1)

            row_results: Dict[str, Any] = {}
            for metric in selected_metrics:
                res = self._run_one_metric(
                    metric,
                    out,
                    ref,
                    context=ctx,
                    timeout_seconds=timeout_seconds,
                )
                row_results[metric.name] = res.to_dict()
                metric_latencies[metric.name].append(res.latency_ms)
                if res.error:
                    metric_errors[metric.name] += 1
                else:
                    metric_scores[metric.name].append(res.score)
                if res.passed is not None:
                    metric_passes[metric.name].append(res.passed)

            per_sample.append({
                "id": sample_id,
                "output": out,
                "reference": ref,
                "scores": row_results,
            })

        summary: Dict[str, Dict[str, Any]] = {}
        for metric in selected_metrics:
            vals = metric_scores[metric.name]
            lats = metric_latencies[metric.name]
            passes = metric_passes[metric.name]
            summary[metric.name] = {
                "mean": round(statistics.fmean(vals), 4) if vals else 0.0,
                "min": round(min(vals), 4) if vals else 0.0,
                "max": round(max(vals), 4) if vals else 0.0,
                "stdev": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
                "avg_latency_ms": round(statistics.fmean(lats), 3) if lats else 0.0,
                "pass_rate": round(sum(1 for p in passes if p) / len(passes), 4) if passes else None,
                "error_count": metric_errors[metric.name],
                "sample_count": len(samples),
                "threshold": metric.threshold,
                "category": metric.category,
            }

        return {
            "summary": summary,
            "samples": per_sample,
            "missing_metrics": missing,
            "total_latency_ms": round((time.perf_counter() - total_start) * 1000.0, 3),
            "compile_stdout": compile_stdout,
        }

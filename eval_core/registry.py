"""
eval_core.registry
------------------
Modular registry for built-in and user-defined custom Python metrics.
Supports:
- Programmatic registration via `registry.register(name, fn_or_metric)`
- Decorator registration via `@register_metric("my_metric", ...)`
- Source-code registration via `registry.register_from_code(...)` with AST safety checks
- Persistent JSON backing store so custom metrics survive across runs
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .metrics import (
    BaseMetric,
    BertScoreMetric,
    BleuMetric,
    CompositeMetric,
    FunctionMetric,
    MeteorMetric,
    RougeMetric,
)
from .sandbox import SandboxError, compile_metric_from_code, validate_metric_code

METRIC_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,47}$")


def validate_metric_name(name: str) -> str:
    clean = (name or "").strip()
    if not METRIC_NAME_RE.match(clean):
        raise ValueError(
            "Metric name must start with a lowercase letter and contain only lowercase letters, numbers, or underscores (2-48 chars)."
        )
    return clean


DEFAULT_CUSTOM_METRICS: List[Dict[str, Any]] = [
    {
        "name": "semantic_lexical_hybrid",
        "description": "Balanced composite of BERTScore (40%), METEOR (30%), and ROUGE-L (30%).",
        "tags": ["hybrid", "recommended", "semantic"],
        "threshold": 0.65,
        "code": """def custom_metric(output: str, reference: str) -> dict:
    \"\"\"Blend semantic similarity (BERTScore) with recall-weighted overlap.\"\"\"
    if not output or not reference:
        return {"score": 0.0, "bertscore": 0.0, "meteor": 0.0, "rougeL": 0.0}

    bert_f1 = calculate_bertscore(output, reference)["f1"]
    meteor = calculate_meteor(output, reference, alpha=0.9, beta=3.0)
    rouge_l = calculate_rouge(output, reference, rouge_type="rougeL")["f1"]
    score = 0.40 * bert_f1 + 0.30 * meteor + 0.30 * rouge_l

    return {
        "score": round(score, 4),
        "bertscore": bert_f1,
        "meteor": meteor,
        "rougeL": rouge_l,
    }""",
    },
    {
        "name": "keyword_coverage",
        "description": "Measures proportion of unique content words from the reference present in the output.",
        "tags": ["grounding", "recall", "keywords"],
        "threshold": 0.60,
        "code": """def custom_metric(output: str, reference: str) -> dict:
    \"\"\"Check how thoroughly the output covers key reference terms.\"\"\"
    stopwords = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "of", "to", "and", "or", "for", "with", "over"}
    ref_words = {w for w in tokenize(reference) if w not in stopwords and len(w) > 2}
    if not ref_words:
        return {"score": 1.0, "matched": 0, "total": 0}
    out_words = set(tokenize(output))
    matched = ref_words & out_words
    score = len(matched) / len(ref_words)
    return {
        "score": round(score, 4),
        "matched": len(matched),
        "total": len(ref_words),
    }""",
    },
    {
        "name": "conciseness_ratio",
        "description": "Lambda-style penalty rewarding outputs close to reference length without verbosity.",
        "tags": ["lambda", "length", "brevity"],
        "threshold": 0.70,
        "code": """lambda output, reference: round(
    (min(len(tokenize(output)), len(tokenize(reference))) /
     max(1, max(len(tokenize(output)), len(tokenize(reference))))),
    4
) if output and reference else 0.0""",
    },
]


class MetricRegistry:
    """Central registry for built-in and custom Python scoring functions."""

    def __init__(self, store_path: Optional[str] = None, load_defaults: bool = False):
        self._metrics: Dict[str, BaseMetric] = {}
        self._sources: Dict[str, Dict[str, Any]] = {}
        self._store_path: Optional[Path] = Path(store_path) if store_path else None
        self._register_builtins()
        if self._store_path is not None:
            self._load_store(seed_defaults=load_defaults)
        elif load_defaults:
            self._seed_defaults()

    def _register_builtins(self) -> None:
        builtins: List[BaseMetric] = [
            BleuMetric(),
            RougeMetric("rouge1"),
            RougeMetric("rouge2"),
            RougeMetric("rougeL"),
            MeteorMetric(),
            BertScoreMetric(),
        ]
        for metric in builtins:
            self._metrics[metric.name] = metric

    def _seed_defaults(self) -> None:
        for entry in DEFAULT_CUSTOM_METRICS:
            try:
                self.register_from_code(
                    name=entry["name"],
                    code=entry["code"],
                    description=entry["description"],
                    tags=entry["tags"],
                    threshold=entry.get("threshold"),
                    persist=False,
                )
            except Exception:
                continue

    def _load_store(self, seed_defaults: bool = True) -> None:
        if not self._store_path:
            return
        if not self._store_path.exists():
            if seed_defaults:
                self._seed_defaults()
                self._save_store()
            return
        try:
            raw = json.loads(self._store_path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                return
            for item in raw:
                if not isinstance(item, dict) or "name" not in item or "code" not in item:
                    continue
                try:
                    self.register_from_code(
                        name=item["name"],
                        code=item["code"],
                        description=item.get("description", ""),
                        tags=item.get("tags") or [],
                        threshold=item.get("threshold"),
                        persist=False,
                        created_at=item.get("created_at"),
                        updated_at=item.get("updated_at"),
                    )
                except Exception:
                    continue
        except (OSError, json.JSONDecodeError):
            if seed_defaults:
                self._seed_defaults()

    def _save_store(self) -> None:
        if not self._store_path:
            return
        self._store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = list(self._sources.values())
        tmp_path = self._store_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, self._store_path)

    def register(
        self,
        name: str,
        metric_or_fn: Any,
        *,
        description: str = "",
        tags: Optional[List[str]] = None,
        threshold: Optional[float] = None,
        source_code: Optional[str] = None,
        persist: bool = False,
    ) -> BaseMetric:
        clean_name = validate_metric_name(name)
        if clean_name in self._metrics and self._metrics[clean_name].category == "builtin":
            raise ValueError(f"Cannot overwrite built-in metric '{clean_name}'.")

        if isinstance(metric_or_fn, BaseMetric):
            metric = metric_or_fn
            metric.name = clean_name
            if description:
                metric.description = description
            if tags is not None:
                metric.tags = list(tags)
            if threshold is not None:
                metric.threshold = threshold
        elif callable(metric_or_fn):
            metric = FunctionMetric(
                name=clean_name,
                func=metric_or_fn,
                description=description,
                category="custom",
                tags=tags or ["custom"],
                threshold=threshold,
            )
        else:
            raise TypeError("Expected a BaseMetric instance or callable(output, reference).")

        self._metrics[clean_name] = metric
        if source_code is not None:
            now = datetime.now(timezone.utc).isoformat()
            prev = self._sources.get(clean_name, {})
            self._sources[clean_name] = {
                "name": clean_name,
                "description": metric.description,
                "tags": metric.tags,
                "threshold": metric.threshold,
                "code": source_code,
                "created_at": prev.get("created_at", now),
                "updated_at": now,
            }
            if persist:
                self._save_store()
        return metric

    def register_from_code(
        self,
        name: str,
        code: str,
        *,
        description: str = "",
        tags: Optional[List[str]] = None,
        threshold: Optional[float] = None,
        persist: bool = True,
        created_at: Optional[str] = None,
        updated_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean_name = validate_metric_name(name)
        if clean_name in self._metrics and self._metrics[clean_name].category == "builtin":
            raise ValueError(f"Cannot overwrite built-in metric '{clean_name}'.")

        validation = validate_metric_code(code)
        if not validation["valid"]:
            raise SandboxError("; ".join(validation["errors"]))

        metric, stdout_text = compile_metric_from_code(
            name=clean_name,
            code=code,
            description=description,
            tags=tags,
            threshold=threshold,
        )
        self._metrics[clean_name] = metric

        now = datetime.now(timezone.utc).isoformat()
        prev = self._sources.get(clean_name, {})
        record = {
            "name": clean_name,
            "description": metric.description,
            "tags": metric.tags,
            "threshold": metric.threshold,
            "code": code,
            "created_at": created_at or prev.get("created_at", now),
            "updated_at": updated_at or now,
        }
        self._sources[clean_name] = record
        if persist:
            self._save_store()

        return {
            **metric.metadata(),
            "code": code,
            "created_at": record["created_at"],
            "updated_at": record["updated_at"],
            "stdout": stdout_text,
        }

    def register_composite(
        self,
        name: str,
        weights: Dict[str, float],
        *,
        description: str = "",
        tags: Optional[List[str]] = None,
        threshold: Optional[float] = None,
    ) -> CompositeMetric:
        clean_name = validate_metric_name(name)
        components = {}
        for comp_name, weight in weights.items():
            if comp_name not in self._metrics:
                raise KeyError(f"Component metric '{comp_name}' is not registered.")
            components[comp_name] = (self._metrics[comp_name], float(weight))
        composite = CompositeMetric(
            name=clean_name,
            components=components,
            description=description,
            tags=tags,
            threshold=threshold,
        )
        self._metrics[clean_name] = composite
        return composite

    def unregister(self, name: str, persist: bool = True) -> bool:
        if name not in self._metrics:
            return False
        if self._metrics[name].category == "builtin":
            raise ValueError(f"Cannot delete built-in metric '{name}'.")
        del self._metrics[name]
        self._sources.pop(name, None)
        if persist:
            self._save_store()
        return True

    def get(self, name: str) -> BaseMetric:
        # Convenience alias: 'rouge' maps to 'rougeL'
        key = "rougeL" if name == "rouge" else name
        if key not in self._metrics:
            raise KeyError(f"Metric '{name}' is not registered.")
        return self._metrics[key]

    def has(self, name: str) -> bool:
        key = "rougeL" if name == "rouge" else name
        return key in self._metrics

    def list_metrics(self) -> List[Dict[str, Any]]:
        result: List[Dict[str, Any]] = []
        for name, metric in self._metrics.items():
            meta = metric.metadata()
            if name in self._sources:
                src = self._sources[name]
                meta["code"] = src.get("code", "")
                meta["created_at"] = src.get("created_at")
                meta["updated_at"] = src.get("updated_at")
            result.append(meta)
        return result


# Global default registry for convenient decorator usage
_GLOBAL_REGISTRY = MetricRegistry(store_path=None, load_defaults=False)


def get_global_registry() -> MetricRegistry:
    return _GLOBAL_REGISTRY


def register_metric(
    name_or_fn: Any = None,
    *,
    description: str = "",
    tags: Optional[List[str]] = None,
    threshold: Optional[float] = None,
    registry: Optional[MetricRegistry] = None,
) -> Callable[..., Any]:
    """Decorator to register a custom Python scoring function seamlessly.

    Usage:
        @register_metric("exact_ci", description="Case-insensitive exact match")
        def exact_ci(output: str, reference: str) -> float:
            return 1.0 if output.strip().lower() == reference.strip().lower() else 0.0
    """
    target = registry or _GLOBAL_REGISTRY

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        metric_name = name_or_fn if isinstance(name_or_fn, str) else getattr(fn, "__name__", "custom")
        target.register(
            metric_name,
            fn,
            description=description or (fn.__doc__ or "").strip().splitlines()[0] if (description or fn.__doc__) else "",
            tags=tags,
            threshold=threshold,
        )
        return fn

    if callable(name_or_fn):
        return decorator(name_or_fn)
    return decorator

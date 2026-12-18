"""
eval_core.runner
----------------
Safe JSON-over-stdin/stdout bridge invoked by the server API via `python3 -I`.
Never interpolates user data into shell strings.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

# Ensure workspace root is importable even under `python3 -I` (isolated mode)
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval_core.engine import MetricsEngine
from eval_core.registry import MetricRegistry
from eval_core.sandbox import SandboxError, validate_metric_code
from eval_core.datasets import DatasetStore, fetch_hf_rows, get_hf_splits, search_hf_datasets

# Confine registry storage strictly inside ROOT_DIR/.eval_core_data/
BASE_DATA_DIR = (ROOT_DIR / ".eval_core_data").resolve()
DEFAULT_STORE_PATH = (BASE_DATA_DIR / "custom_metrics.json").resolve()
DEFAULT_DATASETS_PATH = (BASE_DATA_DIR / "datasets.json").resolve()
if not str(DEFAULT_STORE_PATH).startswith(str(ROOT_DIR.resolve()) + os.sep):
    raise RuntimeError("Invalid metric store path.")
if not str(DEFAULT_DATASETS_PATH).startswith(str(ROOT_DIR.resolve()) + os.sep):
    raise RuntimeError("Invalid dataset store path.")


def _apply_resource_limits() -> None:
    try:
        import resource

        # Cap CPU time to 5 seconds per invocation
        resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    except Exception:
        pass


def handle_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    action = str(payload.get("action", "")).strip()
    registry = MetricRegistry(store_path=str(DEFAULT_STORE_PATH), load_defaults=True)
    engine = MetricsEngine(registry)

    if action == "list":
        return {"ok": True, "metrics": registry.list_metrics()}

    if action == "validate":
        code = str(payload.get("code", ""))
        result = validate_metric_code(code)
        return {"ok": True, **result}

    if action == "register":
        name = str(payload.get("name", ""))
        code = str(payload.get("code", ""))
        description = str(payload.get("description", ""))
        tags = payload.get("tags") if isinstance(payload.get("tags"), list) else []
        tags = [str(t).strip()[:32] for t in tags if str(t).strip()][:8]
        raw_threshold = payload.get("threshold")
        threshold = float(raw_threshold) if raw_threshold is not None and raw_threshold != "" else None
        if threshold is not None:
            threshold = max(0.0, min(1.0, threshold))
        meta = registry.register_from_code(
            name=name,
            code=code,
            description=description[:280],
            tags=tags,
            threshold=threshold,
            persist=True,
        )
        return {"ok": True, "metric": meta, "metrics": registry.list_metrics()}

    if action == "unregister":
        name = str(payload.get("name", ""))
        removed = registry.unregister(name, persist=True)
        return {"ok": True, "removed": removed, "metrics": registry.list_metrics()}

    if action == "execute":
        samples = payload.get("samples")
        if not isinstance(samples, list) or len(samples) == 0:
            raise ValueError("At least one sample {output, reference} is required.")
        if len(samples) > 100:
            raise ValueError("Batch execution is limited to 100 samples per request.")
        metric_names = payload.get("metrics") if isinstance(payload.get("metrics"), list) else None
        inline_metric = payload.get("inline_metric") if isinstance(payload.get("inline_metric"), dict) else None
        report = engine.evaluate_samples(
            samples=samples,
            metric_names=metric_names,
            inline_metric=inline_metric,
            timeout_seconds=2,
        )
        return {"ok": True, **report}

    # --- Live Hugging Face Datasets Actions ---
    dataset_store = DatasetStore(str(DEFAULT_DATASETS_PATH))

    if action == "datasets_list_saved":
        return {"ok": True, "datasets": dataset_store.list_saved()}

    if action == "datasets_save":
        entry = payload.get("dataset")
        if not isinstance(entry, dict):
            raise ValueError("Dataset metadata object is required.")
        return {"ok": True, "datasets": dataset_store.save(entry)}

    if action == "datasets_remove":
        ds_id = str(payload.get("id", ""))
        return {"ok": True, "datasets": dataset_store.remove(ds_id)}

    if action == "datasets_search":
        query = str(payload.get("query", ""))
        limit = int(payload.get("limit", 12))
        sort = str(payload.get("sort", "downloads"))
        return {"ok": True, "datasets": search_hf_datasets(query=query, limit=limit, sort=sort)}

    if action == "datasets_splits":
        ds_id = str(payload.get("dataset", ""))
        return {"ok": True, "dataset": ds_id, "splits": get_hf_splits(ds_id)}

    if action == "datasets_rows":
        ds_id = str(payload.get("dataset", ""))
        config = str(payload.get("config", ""))
        split = str(payload.get("split", ""))
        offset = int(payload.get("offset", 0))
        length = int(payload.get("length", 10))
        return {
            "ok": True,
            **fetch_hf_rows(dataset_id=ds_id, config=config, split=split, offset=offset, length=length),
        }

    raise ValueError(f"Unknown action: '{action}'.")


def main() -> None:
    _apply_resource_limits()
    try:
        raw_input = sys.stdin.read()
        if not raw_input.strip():
            raise ValueError("Empty JSON payload.")
        payload = json.loads(raw_input)
        if not isinstance(payload, dict):
            raise ValueError("Payload must be a JSON object.")
        response = handle_request(payload)
        sys.stdout.write(json.dumps(response))
    except (SandboxError, ValueError, KeyError, TypeError) as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}))
        sys.exit(0)
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        sys.exit(0)


if __name__ == "__main__":
    main()

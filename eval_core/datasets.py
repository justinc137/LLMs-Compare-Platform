"""
eval_core.datasets
------------------
Live Hugging Face Datasets API client, row normalizer, and saved-dataset store.
Strictly restricts outbound requests to official Hugging Face HTTPS API hosts.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

HF_HUB_API = "https://huggingface.co/api/datasets"
HF_DATASETS_SERVER = "https://datasets-server.huggingface.co"
USER_AGENT = "eval-core/0.3.0"
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
HTTP_TIMEOUT_SECONDS = 8

DATASET_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}(?:/[A-Za-z0-9_.-]{1,64})?$")
SAFE_PARAM_RE = re.compile(r"^[A-Za-z0-9_.,-]{1,80}$")

DEFAULT_SAVED_DATASETS: List[Dict[str, Any]] = [
    {
        "id": "rajpurkar/squad_v2",
        "description": "Stanford Question Answering Dataset v2 (extractive QA with unanswerable questions).",
        "downloads": 0,
        "likes": 0,
        "tags": ["question-answering", "english"],
        "config": "squad_v2",
        "split": "validation",
        "num_rows": 11873,
    },
    {
        "id": "truthfulqa/truthful_qa",
        "description": "Benchmark evaluating truthfulness of language model answers across 38 categories.",
        "downloads": 0,
        "likes": 0,
        "tags": ["truthfulness", "generation"],
        "config": "generation",
        "split": "validation",
        "num_rows": 817,
    },
]


def validate_dataset_id(dataset_id: str) -> str:
    clean = (dataset_id or "").strip()
    if not DATASET_ID_RE.match(clean):
        raise ValueError("Invalid Hugging Face dataset ID. Use format 'dataset' or 'org/dataset'.")
    return clean


def _validate_param(value: str, label: str) -> str:
    clean = (value or "").strip()
    if not SAFE_PARAM_RE.match(clean):
        raise ValueError(f"Invalid {label} parameter.")
    return clean


def _hf_get_json(url: str) -> Any:
    """Perform a bounded HTTPS GET request strictly against allowlisted HF hosts."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in {"huggingface.co", "datasets-server.huggingface.co"}:
        raise ValueError("Blocked outbound request to disallowed host.")

    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SECONDS) as resp:
            raw = resp.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ValueError("Dataset API response exceeded maximum allowed size.")
            return json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 401 or exc.code == 403:
            raise ValueError("Dataset requires authentication or is gated on Hugging Face.") from exc
        if exc.code == 404:
            raise ValueError("Dataset, config, or split not found on Hugging Face.") from exc
        raise ValueError(f"Hugging Face API returned HTTP {exc.code}.") from exc
    except urllib.error.URLError as exc:
        raise ValueError(f"Unable to reach Hugging Face API: {exc.reason}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError("Hugging Face API returned invalid JSON.") from exc


def search_hf_datasets(query: str = "", limit: int = 12, sort: str = "downloads") -> List[Dict[str, Any]]:
    """Search public datasets on the Hugging Face Hub."""
    safe_limit = max(1, min(30, int(limit)))
    allowed_sorts = {"downloads", "likes", "lastModified"}
    safe_sort = sort if sort in allowed_sorts else "downloads"

    params: Dict[str, Any] = {
        "limit": safe_limit,
        "sort": safe_sort,
        "direction": -1,
    }
    clean_query = (query or "").strip()[:100]
    if clean_query:
        params["search"] = clean_query

    url = f"{HF_HUB_API}?{urllib.parse.urlencode(params)}"
    data = _hf_get_json(url)
    if not isinstance(data, list):
        return []

    results: List[Dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict) or "id" not in item:
            continue
        raw_tags = item.get("tags") if isinstance(item.get("tags"), list) else []
        clean_tags = [
            str(t).replace("task_categories:", "").replace("language:", "")
            for t in raw_tags
            if isinstance(t, str) and not t.startswith("region:") and not t.startswith("size_categories:")
        ][:4]
        results.append({
            "id": str(item["id"]),
            "author": str(item.get("author") or str(item["id"]).split("/")[0]),
            "description": str(item.get("description") or "").strip()[:240],
            "downloads": int(item.get("downloads") or 0),
            "likes": int(item.get("likes") or 0),
            "tags": clean_tags,
            "gated": bool(item.get("gated")),
            "last_modified": str(item.get("lastModified") or ""),
        })
    return results


def get_hf_splits(dataset_id: str) -> List[Dict[str, str]]:
    """Fetch available configs and splits for a Hugging Face dataset."""
    clean_id = validate_dataset_id(dataset_id)
    url = f"{HF_DATASETS_SERVER}/splits?{urllib.parse.urlencode({'dataset': clean_id})}"
    data = _hf_get_json(url)
    splits = data.get("splits") if isinstance(data, dict) else []
    if not isinstance(splits, list):
        return []
    return [
        {
            "dataset": str(s.get("dataset", clean_id)),
            "config": str(s.get("config", "default")),
            "split": str(s.get("split", "train")),
        }
        for s in splits
        if isinstance(s, dict) and s.get("config") and s.get("split")
    ]


def _flatten_cell(val: Any) -> str:
    """Convert nested HF dataset cell values (dicts like SQuAD answers, lists) into clean readable text."""
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, (int, float, bool)):
        return str(val)
    if isinstance(val, dict):
        # Common QA format: {'text': ['answer1', ...], 'answer_start': [...]}
        if "text" in val and isinstance(val["text"], list):
            texts = [str(x) for x in val["text"] if x is not None and str(x).strip()]
            return texts[0] if texts else ""
        if "value" in val:
            return str(val["value"])
        return json.dumps(val, ensure_ascii=False)[:600]
    if isinstance(val, list):
        if not val:
            return ""
        if all(isinstance(x, (str, int, float)) for x in val):
            return str(val[0]) if len(val) == 1 else " | ".join(str(x) for x in val[:5])
        return json.dumps(val[:3], ensure_ascii=False)[:600]
    return str(val)[:600]


def _detect_columns(features: List[str]) -> Dict[str, str]:
    lower_map = {f.lower(): f for f in features}
    prompt_candidates = ("prompt", "question", "instruction", "input", "query", "article", "document", "text", "context")
    ref_candidates = ("best_answer", "answers", "answer", "reference", "target", "output", "response", "summary", "gold", "correct_answers", "completion")

    suggested_prompt = next((lower_map[c] for c in prompt_candidates if c in lower_map), features[0] if features else "")
    suggested_ref = next(
        (lower_map[c] for c in ref_candidates if c in lower_map and lower_map[c] != suggested_prompt),
        features[1] if len(features) > 1 else suggested_prompt,
    )
    return {"prompt": suggested_prompt, "reference": suggested_ref}


def fetch_hf_rows(
    dataset_id: str,
    config: str,
    split: str,
    offset: int = 0,
    length: int = 10,
) -> Dict[str, Any]:
    """Fetch a paginated slice of normalized rows from Hugging Face Datasets Server."""
    clean_id = validate_dataset_id(dataset_id)
    clean_cfg = _validate_param(config, "config")
    clean_split = _validate_param(split, "split")
    safe_offset = max(0, min(100_000, int(offset)))
    safe_length = max(1, min(25, int(length)))

    query = urllib.parse.urlencode({
        "dataset": clean_id,
        "config": clean_cfg,
        "split": clean_split,
        "offset": safe_offset,
        "length": safe_length,
    })
    url = f"{HF_DATASETS_SERVER}/rows?{query}"
    data = _hf_get_json(url)
    if not isinstance(data, dict):
        raise ValueError("Unexpected response format from Hugging Face Datasets Server.")

    raw_features = data.get("features") if isinstance(data.get("features"), list) else []
    features = [str(f.get("name")) for f in raw_features if isinstance(f, dict) and f.get("name")]

    raw_rows = data.get("rows") if isinstance(data.get("rows"), list) else []
    normalized_rows: List[Dict[str, Any]] = []
    for entry in raw_rows:
        if not isinstance(entry, dict):
            continue
        row_idx = int(entry.get("row_idx", safe_offset + len(normalized_rows)))
        row_obj = entry.get("row") if isinstance(entry.get("row"), dict) else {}
        if not features:
            features = list(row_obj.keys())
        flat = {k: _flatten_cell(row_obj.get(k)) for k in features}
        normalized_rows.append({"row_idx": row_idx, "data": flat})

    suggested = _detect_columns(features)
    num_rows_total = int(data.get("num_rows_total") or len(normalized_rows))

    return {
        "dataset": clean_id,
        "config": clean_cfg,
        "split": clean_split,
        "offset": safe_offset,
        "length": safe_length,
        "num_rows_total": num_rows_total,
        "features": features,
        "rows": normalized_rows,
        "suggested_prompt_col": suggested["prompt"],
        "suggested_ref_col": suggested["reference"],
    }


class DatasetStore:
    """Persists pinned/saved Hugging Face datasets inside .eval_core_data/datasets.json."""

    def __init__(self, store_path: str):
        self.store_path = Path(store_path)

    def _read(self) -> List[Dict[str, Any]]:
        if not self.store_path.exists():
            self._write(DEFAULT_SAVED_DATASETS)
            return list(DEFAULT_SAVED_DATASETS)
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [item for item in raw if isinstance(item, dict) and item.get("id")]
        except (OSError, json.JSONDecodeError):
            pass
        return list(DEFAULT_SAVED_DATASETS)

    def _write(self, items: List[Dict[str, Any]]) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.store_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(items, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.store_path)

    def list_saved(self) -> List[Dict[str, Any]]:
        return self._read()

    def save(self, entry: Dict[str, Any]) -> List[Dict[str, Any]]:
        clean_id = validate_dataset_id(str(entry.get("id", "")))
        items = self._read()
        now = datetime.now(timezone.utc).isoformat()
        record = {
            "id": clean_id,
            "description": str(entry.get("description") or "").strip()[:240],
            "downloads": int(entry.get("downloads") or 0),
            "likes": int(entry.get("likes") or 0),
            "tags": [str(t)[:32] for t in (entry.get("tags") or []) if str(t).strip()][:5],
            "config": str(entry.get("config") or "").strip()[:80],
            "split": str(entry.get("split") or "").strip()[:80],
            "num_rows": int(entry.get("num_rows") or 0),
            "saved_at": now,
        }
        updated = [item for item in items if item.get("id") != clean_id]
        updated.insert(0, record)
        self._write(updated[:30])
        return updated[:30]

    def remove(self, dataset_id: str) -> List[Dict[str, Any]]:
        clean_id = validate_dataset_id(dataset_id)
        items = self._read()
        updated = [item for item in items if item.get("id") != clean_id]
        self._write(updated)
        return updated

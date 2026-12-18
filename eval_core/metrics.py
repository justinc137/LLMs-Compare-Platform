"""
eval_core.metrics
-----------------
Core metric primitives and built-in NLP evaluation metrics:
- BLEU (modified n-gram precision + brevity penalty)
- ROUGE (ROUGE-1, ROUGE-2, ROUGE-L)
- METEOR (precision/recall harmonic mean + stemming + chunk penalty)
- BERTScore (contextual token embedding cosine alignment with optional bert_score backend)
- Extensible BaseMetric, FunctionMetric, LambdaMetric, CompositeMetric, ThresholdMetric
"""

from __future__ import annotations

import abc
import math
import re
from collections import Counter
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Text Utilities
# ---------------------------------------------------------------------------
def tokenize(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric tokens."""
    if not text:
        return []
    return re.findall(r"\b\w+\b", str(text).lower())


def get_ngrams(tokens: List[str], n: int) -> Counter:
    """Generate an n-gram frequency counter from a token sequence."""
    if n <= 0 or len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def clamp_score(value: Any, min_val: float = 0.0, max_val: float = 1.0) -> float:
    """Safely coerce a metric return value to a bounded float."""
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, dict):
        for key in ("score", "f1", "value"):
            if key in value:
                return clamp_score(value[key], min_val, max_val)
        raise ValueError("Metric dict return value must contain 'score', 'f1', or 'value'.")
    num = float(value)
    if math.isnan(num) or math.isinf(num):
        return 0.0
    return round(max(min_val, min(max_val, num)), 4)


# ---------------------------------------------------------------------------
# 1. BLEU Metric
# ---------------------------------------------------------------------------
def calculate_bleu(
    prediction: str,
    reference: str,
    max_n: int = 4,
    weights: Optional[Tuple[float, ...]] = None,
    smooth: bool = True,
) -> float:
    """Calculate sentence-level BLEU score with optional Laplace smoothing."""
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0

    max_n = max(1, min(6, int(max_n)))
    if weights is None:
        weights = tuple(1.0 / max_n for _ in range(max_n))

    c, r = len(pred_tokens), len(ref_tokens)
    bp = 1.0 if c > r else math.exp(1.0 - (float(r) / float(c)))

    precisions: List[float] = []
    for n in range(1, max_n + 1):
        pred_ngrams = get_ngrams(pred_tokens, n)
        ref_ngrams = get_ngrams(ref_tokens, n)
        total_pred = sum(pred_ngrams.values())
        if total_pred == 0:
            p = 0.0
        else:
            clipped = sum(min(count, ref_ngrams[ng]) for ng, count in pred_ngrams.items())
            p = (clipped + 1.0) / (total_pred + 1.0) if smooth else clipped / total_pred
        precisions.append(p)

    if any(p <= 0.0 for p in precisions):
        return 0.0

    log_sum = sum(w * math.log(p) for w, p in zip(weights, precisions))
    return round(max(0.0, min(1.0, float(bp * math.exp(log_sum)))), 4)


# ---------------------------------------------------------------------------
# 2. ROUGE Metric
# ---------------------------------------------------------------------------
def _lcs_length(seq1: List[str], seq2: List[str]) -> int:
    m, n = len(seq1), len(seq2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq1[i - 1] == seq2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]


def calculate_rouge(
    prediction: str,
    reference: str,
    rouge_type: str = "rougeL",
) -> Dict[str, float]:
    """Calculate ROUGE-1, ROUGE-2, or ROUGE-L precision, recall, and F1."""
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    rtype = rouge_type.lower().replace("-", "").replace("_", "")
    if rtype == "rouge1":
        p_counts, r_counts = Counter(pred_tokens), Counter(ref_tokens)
        overlap = sum(min(count, r_counts[t]) for t, count in p_counts.items())
        p = overlap / len(pred_tokens)
        r = overlap / len(ref_tokens)
    elif rtype == "rouge2":
        p_ngrams, r_ngrams = get_ngrams(pred_tokens, 2), get_ngrams(ref_tokens, 2)
        overlap = sum(min(count, r_ngrams[ng]) for ng, count in p_ngrams.items())
        p_total, r_total = sum(p_ngrams.values()), sum(r_ngrams.values())
        p = overlap / p_total if p_total > 0 else 0.0
        r = overlap / r_total if r_total > 0 else 0.0
    else:
        lcs = _lcs_length(pred_tokens, ref_tokens)
        p = lcs / len(pred_tokens)
        r = lcs / len(ref_tokens)

    f1 = (2.0 * p * r) / (p + r) if (p + r) > 0 else 0.0
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
    }


def calculate_rouge_f1(prediction: str, reference: str, rouge_type: str = "rougeL") -> float:
    return calculate_rouge(prediction, reference, rouge_type=rouge_type)["f1"]


# ---------------------------------------------------------------------------
# 3. METEOR Metric
# ---------------------------------------------------------------------------
def _stem(word: str) -> str:
    suffixes = (
        "tional", "ment", "able", "ness", "tion", "ing", "ful", "est", "ly", "ed", "es", "er", "s"
    )
    for s in suffixes:
        if word.endswith(s) and len(word) > len(s) + 2:
            return word[: -len(s)]
    return word


def calculate_meteor(
    prediction: str,
    reference: str,
    alpha: float = 0.9,
    beta: float = 3.0,
    gamma: float = 0.5,
) -> float:
    """Calculate METEOR score with exact/stem alignment and fragmentation penalty."""
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0

    ref_matched = [False] * len(ref_tokens)
    pred_matched = [False] * len(pred_tokens)
    alignments: List[Tuple[int, int]] = []

    for i, p_tok in enumerate(pred_tokens):
        for j, r_tok in enumerate(ref_tokens):
            if not ref_matched[j] and p_tok == r_tok:
                alignments.append((i, j))
                pred_matched[i] = True
                ref_matched[j] = True
                break

    for i, p_tok in enumerate(pred_tokens):
        if pred_matched[i]:
            continue
        p_stem = _stem(p_tok)
        for j, r_tok in enumerate(ref_tokens):
            if not ref_matched[j] and p_stem == _stem(r_tok):
                alignments.append((i, j))
                pred_matched[i] = True
                ref_matched[j] = True
                break

    num_matches = len(alignments)
    if num_matches == 0:
        return 0.0

    p = num_matches / len(pred_tokens)
    r = num_matches / len(ref_tokens)
    f_mean = (p * r) / (alpha * p + (1.0 - alpha) * r)

    alignments.sort(key=lambda pair: pair[0])
    chunks = 1
    for k in range(1, len(alignments)):
        if alignments[k][1] != alignments[k - 1][1] + 1:
            chunks += 1

    penalty = gamma * ((chunks / num_matches) ** beta)
    score = f_mean * (1.0 - min(1.0, penalty))
    return round(float(max(0.0, min(1.0, score))), 4)


# ---------------------------------------------------------------------------
# 4. BERTScore Metric
# ---------------------------------------------------------------------------
def _pseudo_context_embedding(token: str, position: int, total_len: int) -> List[float]:
    dim = 32
    vec = [0.0] * dim
    for i, ch in enumerate(token):
        h = (ord(ch) * 31 + i) % dim
        vec[h] += 1.0
        if i + 1 < len(token):
            bi = (ord(ch) * 131 + ord(token[i + 1])) % dim
            vec[bi] += 1.5
    pos_norm = position / max(1, total_len)
    vec[0] += math.sin(pos_norm * math.pi)
    vec[1] += math.cos(pos_norm * math.pi)
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0 else vec


def _cosine_similarity(v1: List[float], v2: List[float]) -> float:
    return max(0.0, min(1.0, sum(a * b for a, b in zip(v1, v2))))


def calculate_bertscore(
    prediction: str,
    reference: str,
    model_type: str = "bert-base-uncased",
    use_external_if_available: bool = False,
) -> Dict[str, float]:
    """
    Calculate BERTScore precision, recall, and F1.
    Uses pure-Python contextual alignment by default for deterministic, fast execution,
    or the optional `bert_score` package when `use_external_if_available=True`.
    """
    if use_external_if_available:
        try:
            import bert_score  # type: ignore

            P, R, F1 = bert_score.score(
                [prediction], [reference], model_type=model_type, verbose=False
            )
            return {
                "precision": round(float(P[0]), 4),
                "recall": round(float(R[0]), 4),
                "f1": round(float(F1[0]), 4),
            }
        except Exception:
            pass

    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    pred_vecs = [_pseudo_context_embedding(t, i, len(pred_tokens)) for i, t in enumerate(pred_tokens)]
    ref_vecs = [_pseudo_context_embedding(t, i, len(ref_tokens)) for i, t in enumerate(ref_tokens)]

    precision = sum(max(_cosine_similarity(pv, rv) for rv in ref_vecs) for pv in pred_vecs) / len(pred_vecs)
    recall = sum(max(_cosine_similarity(rv, pv) for pv in pred_vecs) for rv in ref_vecs) / len(ref_vecs)
    f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
    }


def calculate_bertscore_f1(prediction: str, reference: str) -> float:
    return calculate_bertscore(prediction, reference)["f1"]


# ---------------------------------------------------------------------------
# Structured Result & Base Metric Interfaces
# ---------------------------------------------------------------------------
@dataclass
class MetricResult:
    """Structured result emitted by a metric evaluation."""

    metric: str
    score: float
    passed: Optional[bool] = None
    details: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BaseMetric(abc.ABC):
    """Abstract base class for all modular evaluation metrics."""

    name: str = "custom"
    description: str = ""
    category: str = "custom"
    tags: List[str] = []
    threshold: Optional[float] = None

    def __init__(
        self,
        name: Optional[str] = None,
        description: Optional[str] = None,
        category: Optional[str] = None,
        tags: Optional[List[str]] = None,
        threshold: Optional[float] = None,
    ):
        self.name = name if name is not None else self.__class__.name
        self.description = description if description is not None else self.__class__.description
        self.category = category if category is not None else self.__class__.category
        self.tags = list(tags) if tags is not None else list(self.__class__.tags)
        self.threshold = threshold if threshold is not None else self.__class__.threshold

    @abc.abstractmethod
    def score(
        self,
        output: str,
        reference: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Score a single (output, reference) pair and return a float in [0.0, 1.0]."""
        raise NotImplementedError

    def compute_single(
        self,
        prediction: str,
        reference: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Alias compatible with earlier eval_metrics.py callers."""
        return self.score(prediction, reference, context=context)

    def compute_batch(
        self,
        predictions: List[str],
        references: List[str],
        contexts: Optional[List[Optional[Dict[str, Any]]]] = None,
    ) -> float:
        if not predictions or not references:
            return 0.0
        scores: List[float] = []
        for idx, (pred, ref) in enumerate(zip(predictions, references)):
            ctx = contexts[idx] if contexts and idx < len(contexts) else None
            scores.append(self.score(pred, ref, context=ctx))
        return round(sum(scores) / len(scores), 4) if scores else 0.0

    def evaluate(
        self,
        output: str,
        reference: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> MetricResult:
        raw = self.score(output, reference, context=context)
        val = clamp_score(raw)
        passed = val >= self.threshold if self.threshold is not None else None
        return MetricResult(metric=self.name, score=val, passed=passed)

    def metadata(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "tags": self.tags,
            "threshold": self.threshold,
            "is_builtin": self.category == "builtin",
        }


class BleuMetric(BaseMetric):
    def __init__(self, max_n: int = 4, smooth: bool = True):
        super().__init__(
            name="bleu",
            description="Modified n-gram precision (1-4) with brevity penalty and smoothing.",
            category="builtin",
            tags=["lexical", "n-gram", "precision"],
        )
        self.max_n = max_n
        self.smooth = smooth

    def score(self, output: str, reference: str, context: Optional[Dict[str, Any]] = None) -> float:
        return calculate_bleu(output, reference, max_n=self.max_n, smooth=self.smooth)


class RougeMetric(BaseMetric):
    def __init__(self, rouge_type: str = "rougeL"):
        labels = {
            "rouge1": "Unigram overlap recall-oriented F1 measure.",
            "rouge2": "Bigram overlap recall-oriented F1 measure.",
            "rougeL": "Longest common subsequence (ROUGE-L) F1 measure.",
        }
        super().__init__(
            name=rouge_type,
            description=labels.get(rouge_type, f"{rouge_type} F1 measure."),
            category="builtin",
            tags=["lexical", "recall", "summarization"],
        )
        self.rouge_type = rouge_type

    def score(self, output: str, reference: str, context: Optional[Dict[str, Any]] = None) -> float:
        return calculate_rouge_f1(output, reference, rouge_type=self.rouge_type)

    def evaluate(self, output: str, reference: str, context: Optional[Dict[str, Any]] = None) -> MetricResult:
        details = calculate_rouge(output, reference, rouge_type=self.rouge_type)
        val = clamp_score(details["f1"])
        passed = val >= self.threshold if self.threshold is not None else None
        return MetricResult(metric=self.name, score=val, passed=passed, details=details)


class MeteorMetric(BaseMetric):
    def __init__(self, alpha: float = 0.9, beta: float = 3.0, gamma: float = 0.5):
        super().__init__(
            name="meteor",
            description="Recall-weighted harmonic mean with stemming and chunk fragmentation penalty.",
            category="builtin",
            tags=["lexical", "stemming", "recall"],
        )
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def score(self, output: str, reference: str, context: Optional[Dict[str, Any]] = None) -> float:
        return calculate_meteor(output, reference, alpha=self.alpha, beta=self.beta, gamma=self.gamma)


class BertScoreMetric(BaseMetric):
    def __init__(self, model_type: str = "bert-base-uncased"):
        super().__init__(
            name="bertscore",
            description="Contextual token embedding cosine similarity (Precision, Recall, F1).",
            category="builtin",
            tags=["semantic", "embeddings", "f1"],
        )
        self.model_type = model_type

    def score(self, output: str, reference: str, context: Optional[Dict[str, Any]] = None) -> float:
        return calculate_bertscore_f1(output, reference)

    def evaluate(self, output: str, reference: str, context: Optional[Dict[str, Any]] = None) -> MetricResult:
        details = calculate_bertscore(output, reference, model_type=self.model_type)
        val = clamp_score(details["f1"])
        passed = val >= self.threshold if self.threshold is not None else None
        return MetricResult(metric=self.name, score=val, passed=passed, details=details)


class FunctionMetric(BaseMetric):
    """Wraps any user-defined Python callable `(output, reference[, context]) -> float | dict`."""

    def __init__(
        self,
        name: str,
        func: Callable[..., Any],
        description: str = "",
        category: str = "custom",
        tags: Optional[List[str]] = None,
        threshold: Optional[float] = None,
        accepts_context: bool = False,
    ):
        super().__init__(name=name, description=description, category=category, tags=tags, threshold=threshold)
        self.func = func
        self.accepts_context = accepts_context

    def _invoke(self, output: str, reference: str, context: Optional[Dict[str, Any]] = None) -> Any:
        if self.accepts_context:
            return self.func(output, reference, context or {})
        return self.func(output, reference)

    def score(self, output: str, reference: str, context: Optional[Dict[str, Any]] = None) -> float:
        raw = self._invoke(output, reference, context=context)
        return clamp_score(raw)

    def evaluate(self, output: str, reference: str, context: Optional[Dict[str, Any]] = None) -> MetricResult:
        raw = self._invoke(output, reference, context=context)
        details: Dict[str, Any] = {}
        if isinstance(raw, dict):
            details = {k: v for k, v in raw.items() if k not in ("score", "value")}
        val = clamp_score(raw)
        passed = val >= self.threshold if self.threshold is not None else None
        return MetricResult(metric=self.name, score=val, passed=passed, details=details)


class LambdaMetric(FunctionMetric):
    """Semantic alias for lambda-defined custom scoring functions."""


class CompositeMetric(BaseMetric):
    """Weighted combination of multiple registered or instantiated metrics."""

    def __init__(
        self,
        name: str,
        components: Dict[str, Tuple[BaseMetric, float]],
        description: str = "",
        tags: Optional[List[str]] = None,
        threshold: Optional[float] = None,
    ):
        super().__init__(
            name=name,
            description=description or f"Weighted composite of {', '.join(components.keys())}",
            category="composite",
            tags=list(tags or ["composite"]),
            threshold=threshold,
        )
        self.components = components

    def score(self, output: str, reference: str, context: Optional[Dict[str, Any]] = None) -> float:
        return self.evaluate(output, reference, context=context).score

    def evaluate(self, output: str, reference: str, context: Optional[Dict[str, Any]] = None) -> MetricResult:
        total_weight = sum(w for _, w in self.components.values() if w > 0)
        if total_weight <= 0:
            return MetricResult(metric=self.name, score=0.0, passed=False if self.threshold is not None else None)
        breakdown: Dict[str, float] = {}
        weighted_sum = 0.0
        for comp_name, (metric, weight) in self.components.items():
            if weight <= 0:
                continue
            comp_score = clamp_score(metric.score(output, reference, context=context))
            breakdown[comp_name] = comp_score
            weighted_sum += comp_score * weight
        final_score = clamp_score(weighted_sum / total_weight)
        passed = final_score >= self.threshold if self.threshold is not None else None
        return MetricResult(
            metric=self.name,
            score=final_score,
            passed=passed,
            details={"components": breakdown},
        )


class ThresholdMetric(BaseMetric):
    """Wraps a metric and returns 1.0 when score >= threshold, else 0.0."""

    def __init__(self, name: str, metric: BaseMetric, threshold: float = 0.5):
        super().__init__(
            name=name,
            description=f"Binary pass/fail gate on {metric.name} >= {threshold}",
            category="custom",
            tags=["gate", "threshold"],
            threshold=threshold,
        )
        self.metric = metric

    def score(self, output: str, reference: str, context: Optional[Dict[str, Any]] = None) -> float:
        val = clamp_score(self.metric.score(output, reference, context=context))
        return 1.0 if val >= (self.threshold or 0.5) else 0.0

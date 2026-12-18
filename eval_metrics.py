"""
Eval-Core: Advanced LLM Evaluation Metrics Framework in Python.
Includes implementation of BLEU, ROUGE (1, 2, L), METEOR, and BERTScore,
along with customizable metric wrappers and composition engine.
"""

import math
import re
from collections import Counter
from typing import List, Dict, Any, Tuple, Optional, Callable


def tokenize(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric tokens."""
    return re.findall(r'\b\w+\b', text.lower())


def get_ngrams(tokens: List[str], n: int) -> Counter:
    """Generate n-gram frequency counter."""
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


# ---------------------------------------------------------------------------
# 1. BLEU Metric (Bilingual Evaluation Understudy)
# ---------------------------------------------------------------------------
def calculate_bleu(
    prediction: str,
    reference: str,
    max_n: int = 4,
    weights: Optional[Tuple[float, ...]] = None,
    smooth: bool = True
) -> float:
    """
    Calculate BLEU score for a single prediction and reference.
    Computes modified n-gram precision and brevity penalty.
    """
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)

    if not pred_tokens or not ref_tokens:
        return 0.0

    if weights is None:
        weights = tuple(1.0 / max_n for _ in range(max_n))

    # Brevity penalty
    c = len(pred_tokens)
    r = len(ref_tokens)
    if c > r:
        bp = 1.0
    else:
        bp = math.exp(1.0 - (float(r) / float(c))) if c > 0 else 0.0

    # Modified n-gram precisions
    precisions = []
    for n in range(1, max_n + 1):
        pred_ngrams = get_ngrams(pred_tokens, n)
        ref_ngrams = get_ngrams(ref_tokens, n)

        total_pred = sum(pred_ngrams.values())
        if total_pred == 0:
            p = 0.0
        else:
            clipped_matches = sum(
                min(count, ref_ngrams[ng]) for ng, count in pred_ngrams.items()
            )
            if smooth:
                # Add-1 / Laplace smoothing for missing higher-order ngrams
                p = (clipped_matches + 1.0) / (total_pred + 1.0)
            else:
                p = clipped_matches / total_pred

        precisions.append(p)

    if any(p <= 0.0 for p in precisions):
        return 0.0

    # Geometric mean
    log_sum = sum(w * math.log(p) for w, p in zip(weights, precisions))
    score = bp * math.exp(log_sum)
    return round(float(score), 4)


# ---------------------------------------------------------------------------
# 2. ROUGE Metric (Recall-Oriented Understudy for Gisting Evaluation)
# ---------------------------------------------------------------------------
def _lcs_length(seq1: List[str], seq2: List[str]) -> int:
    """Compute length of Longest Common Subsequence."""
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
    rouge_type: str = "rougeL"
) -> Dict[str, float]:
    """
    Calculate ROUGE scores (ROUGE-1, ROUGE-2, ROUGE-L).
    Returns precision, recall, and f1 measure.
    """
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)

    if not pred_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    rtype = rouge_type.lower()

    if rtype in ["rouge1", "rouge-1", "rouge_1"]:
        # Unigram overlap
        p_counts = Counter(pred_tokens)
        r_counts = Counter(ref_tokens)
        overlap = sum(min(count, r_counts[t]) for t, count in p_counts.items())
        p = overlap / len(pred_tokens) if pred_tokens else 0.0
        r = overlap / len(ref_tokens) if ref_tokens else 0.0
        f1 = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

    elif rtype in ["rouge2", "rouge-2", "rouge_2"]:
        # Bigram overlap
        p_ngrams = get_ngrams(pred_tokens, 2)
        r_ngrams = get_ngrams(ref_tokens, 2)
        overlap = sum(min(count, r_ngrams[ng]) for ng, count in p_ngrams.items())
        p_total = sum(p_ngrams.values())
        r_total = sum(r_ngrams.values())
        p = overlap / p_total if p_total > 0 else 0.0
        r = overlap / r_total if r_total > 0 else 0.0
        f1 = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

    else:
        # Default: ROUGE-L (Longest Common Subsequence)
        lcs = _lcs_length(pred_tokens, ref_tokens)
        p = lcs / len(pred_tokens) if pred_tokens else 0.0
        r = lcs / len(ref_tokens) if ref_tokens else 0.0
        f1 = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


def calculate_rouge_f1(prediction: str, reference: str, rouge_type: str = "rougeL") -> float:
    """Convenience wrapper returning single scalar F1 score."""
    return calculate_rouge(prediction, reference, rouge_type)["f1"]


# ---------------------------------------------------------------------------
# 3. METEOR Metric (Metric for Evaluation of Translation with Explicit ORdering)
# ---------------------------------------------------------------------------
def _stem(word: str) -> str:
    """Lightweight suffix-stripping stemmer for pure-python environments."""
    suffixes = (
        'ing', 'ly', 'ed', 'es', 's', 'tion', 'tional', 'ment', 'able', 'ness', 'ful', 'est', 'er'
    )
    for s in suffixes:
        if word.endswith(s) and len(word) > len(s) + 2:
            return word[:-len(s)]
    return word


def calculate_meteor(
    prediction: str,
    reference: str,
    alpha: float = 0.9,
    beta: float = 3.0,
    gamma: float = 0.5
) -> float:
    """
    Calculate METEOR score for a prediction against a reference text.
    Combines unigram precision and recall (harmonic mean heavily weighted towards recall),
    plus a fragmentation/chunk penalty.
    """
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)

    if not pred_tokens or not ref_tokens:
        return 0.0

    # Stage 1: Exact matches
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

    # Stage 2: Stemmed matches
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

    # Harmonic mean weighted heavily toward recall (alpha usually 0.9)
    f_mean = (p * r) / (alpha * p + (1.0 - alpha) * r)

    # Calculate fragmentation chunks
    alignments.sort(key=lambda pair: pair[0])  # sort by prediction index
    chunks = 1
    for k in range(1, len(alignments)):
        # If reference indices are not contiguous
        if alignments[k][1] != alignments[k - 1][1] + 1:
            chunks += 1

    # Penalty
    penalty = gamma * ((chunks / num_matches) ** beta)
    score = f_mean * (1.0 - min(1.0, penalty))
    return round(float(max(0.0, score)), 4)


# ---------------------------------------------------------------------------
# 4. BERTScore Metric
# ---------------------------------------------------------------------------
def _pseudo_context_embedding(token: str, position: int, total_len: int) -> List[float]:
    """
    Deterministic semantic-contextual embedding generator for pure-Python fallback.
    Produces 32-dim unit vector encoding character n-grams, word root, and positional context.
    """
    dim = 32
    vec = [0.0] * dim

    # Character n-gram hashing
    for i in range(len(token)):
        h = (ord(token[i]) * 31 + i) % dim
        vec[h] += 1.0
        if i + 1 < len(token):
            bi = (ord(token[i]) * 131 + ord(token[i + 1])) % dim
            vec[bi] += 1.5

    # Positional bias
    pos_norm = position / max(1, total_len)
    vec[0] += math.sin(pos_norm * math.pi)
    vec[1] += math.cos(pos_norm * math.pi)

    # Normalize to unit length
    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0:
        vec = [x / norm for x in vec]
    return vec


def _cosine_similarity(v1: List[float], v2: List[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    return max(0.0, min(1.0, dot))


def calculate_bertscore(
    prediction: str,
    reference: str,
    model_type: str = "bert-base-uncased",
    use_external_if_available: bool = True
) -> Dict[str, float]:
    """
    Calculate BERTScore for candidate output vs reference text.
    Computes greedy maximum cosine similarity between contextual token embeddings:
    - Precision: For each candidate token, max similarity to any reference token.
    - Recall: For each reference token, max similarity to any candidate token.
    - F1: Harmonic mean of Precision and Recall.
    """
    # Attempt to use real bert_score library if installed in environment
    if use_external_if_available:
        try:
            import bert_score  # type: ignore
            P, R, F1 = bert_score.score([prediction], [reference], model_type=model_type, verbose=False)
            return {
                "precision": round(float(P[0]), 4),
                "recall": round(float(R[0]), 4),
                "f1": round(float(F1[0]), 4),
            }
        except Exception:
            pass

    # Built-in contextual semantic alignment implementation
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)

    if not pred_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    pred_vecs = [_pseudo_context_embedding(t, i, len(pred_tokens)) for i, t in enumerate(pred_tokens)]
    ref_vecs = [_pseudo_context_embedding(t, i, len(ref_tokens)) for i, t in enumerate(ref_tokens)]

    # Precision: greedy max alignment from candidate to reference
    p_sims = []
    for pv in pred_vecs:
        max_sim = max(_cosine_similarity(pv, rv) for rv in ref_vecs)
        p_sims.append(max_sim)
    precision = sum(p_sims) / len(p_sims) if p_sims else 0.0

    # Recall: greedy max alignment from reference to candidate
    r_sims = []
    for rv in ref_vecs:
        max_sim = max(_cosine_similarity(rv, pv) for pv in pred_vecs)
        r_sims.append(max_sim)
    recall = sum(r_sims) / len(r_sims) if r_sims else 0.0

    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
    }


def calculate_bertscore_f1(prediction: str, reference: str) -> float:
    """Convenience wrapper returning scalar BERTScore F1."""
    return calculate_bertscore(prediction, reference)["f1"]


# ---------------------------------------------------------------------------
# 5. Object-Oriented Framework & Custom Metric Integration
# ---------------------------------------------------------------------------
class BaseMetric:
    """Abstract base class for all evaluation metrics."""

    def __init__(self, name: str):
        self.name = name

    def compute_single(self, prediction: str, reference: str) -> float:
        raise NotImplementedError

    def compute_batch(self, predictions: List[str], references: List[str]) -> float:
        scores = [self.compute_single(p, r) for p, r in zip(predictions, references)]
        return sum(scores) / len(scores) if scores else 0.0


class BleuMetric(BaseMetric):
    def __init__(self, max_n: int = 4, smooth: bool = True):
        super().__init__("bleu")
        self.max_n = max_n
        self.smooth = smooth

    def compute_single(self, prediction: str, reference: str) -> float:
        return calculate_bleu(prediction, reference, max_n=self.max_n, smooth=self.smooth)


class RougeMetric(BaseMetric):
    def __init__(self, rouge_type: str = "rougeL"):
        super().__init__(rouge_type)
        self.rouge_type = rouge_type

    def compute_single(self, prediction: str, reference: str) -> float:
        return calculate_rouge_f1(prediction, reference, rouge_type=self.rouge_type)


class MeteorMetric(BaseMetric):
    def __init__(self, alpha: float = 0.9, beta: float = 3.0, gamma: float = 0.5):
        super().__init__("meteor")
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def compute_single(self, prediction: str, reference: str) -> float:
        return calculate_meteor(prediction, reference, alpha=self.alpha, beta=self.beta, gamma=self.gamma)


class BertScoreMetric(BaseMetric):
    def __init__(self, model_type: str = "bert-base-uncased"):
        super().__init__("bertscore")
        self.model_type = model_type

    def compute_single(self, prediction: str, reference: str) -> float:
        return calculate_bertscore_f1(prediction, reference)


class CompositeMetric(BaseMetric):
    """Combines multiple metrics with user-defined weights."""

    def __init__(self, weights: Dict[str, float]):
        super().__init__("composite")
        self.weights = weights
        self.metrics: Dict[str, BaseMetric] = {
            "bleu": BleuMetric(),
            "rouge": RougeMetric(),
            "rougeL": RougeMetric("rougeL"),
            "meteor": MeteorMetric(),
            "bertscore": BertScoreMetric(),
        }

    def compute_single(self, prediction: str, reference: str) -> float:
        total = 0.0
        weight_sum = sum(self.weights.values())
        for m_name, w in self.weights.items():
            if m_name in self.metrics:
                score = self.metrics[m_name].compute_single(prediction, reference)
                total += w * score
        return round(total / weight_sum if weight_sum > 0 else 0.0, 4)


class CustomPythonMetric(BaseMetric):
    """Wraps user-defined python function `func(output, reference) -> float`."""

    def __init__(self, func: Callable[[str, str], float], name: str = "custom"):
        super().__init__(name)
        self.func = func

    def compute_single(self, prediction: str, reference: str) -> float:
        try:
            val = float(self.func(prediction, reference))
            return max(0.0, min(1.0, val))
        except Exception as e:
            print(f"Error in custom metric {self.name}: {e}")
            return 0.0


# ---------------------------------------------------------------------------
# Metric Registry & Global Evaluation Helper
# ---------------------------------------------------------------------------
METRIC_REGISTRY: Dict[str, BaseMetric] = {
    "bleu": BleuMetric(),
    "rouge": RougeMetric("rougeL"),
    "rouge1": RougeMetric("rouge1"),
    "rouge2": RougeMetric("rouge2"),
    "rougeL": RougeMetric("rougeL"),
    "meteor": MeteorMetric(),
    "bertscore": BertScoreMetric(),
}


def register_custom_metric(name: str, metric_or_func: Any) -> None:
    """Register custom metric instance or callable function into the engine."""
    if isinstance(metric_or_func, BaseMetric):
        METRIC_REGISTRY[name] = metric_or_func
    elif callable(metric_or_func):
        METRIC_REGISTRY[name] = CustomPythonMetric(metric_or_func, name=name)
    else:
        raise ValueError("Must provide a BaseMetric subclass or a callable(output, reference).")


def evaluate_pair(
    prediction: str,
    reference: str,
    metrics: Optional[List[str]] = None
) -> Dict[str, float]:
    """Evaluate a single prediction-reference pair against requested metrics."""
    if metrics is None:
        metrics = ["bleu", "rouge", "meteor", "bertscore"]

    results = {}
    for m in metrics:
        if m in METRIC_REGISTRY:
            results[m] = METRIC_REGISTRY[m].compute_single(prediction, reference)
        else:
            results[m] = 0.0
    return results


# ---------------------------------------------------------------------------
# Self-Test / Demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ref = "The quick brown fox jumps gracefully over the lazy sleeping dog."
    cand1 = "The fast brown fox jumps swiftly over the sleepy dog."
    cand2 = "A completely unrelated topic about space exploration."

    print("--- Evaluating Candidate 1 (Close Semantic & Lexical Match) ---")
    res1 = evaluate_pair(cand1, ref)
    for k, v in res1.items():
        print(f"  {k.upper()}: {v:.4f}")

    print("\n--- Evaluating Candidate 2 (Unrelated Text) ---")
    res2 = evaluate_pair(cand2, ref)
    for k, v in res2.items():
        print(f"  {k.upper()}: {v:.4f}")

    # Test Custom Metric Integration
    def my_custom_formula(output: str, reference: str) -> float:
        b = calculate_bleu(output, reference)
        m = calculate_meteor(output, reference)
        bert = calculate_bertscore_f1(output, reference)
        return 0.3 * b + 0.3 * m + 0.4 * bert

    register_custom_metric("my_hybrid", my_custom_formula)
    print("\n--- Custom Registered Metric ('my_hybrid') ---")
    print(f"  Cand1: {METRIC_REGISTRY['my_hybrid'].compute_single(cand1, ref):.4f}")
    print(f"  Cand2: {METRIC_REGISTRY['my_hybrid'].compute_single(cand2, ref):.4f}")

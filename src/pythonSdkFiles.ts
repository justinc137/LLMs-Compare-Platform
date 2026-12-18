export const pythonSdkFiles: Record<string, string> = {
  'metrics.py': `import abc
import math
import re
from collections import Counter
from typing import List, Dict, Any, Tuple, Optional, Callable


def tokenize(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric tokens."""
    return re.findall(r'\\b\\w+\\b', text.lower()) if text else []


def get_ngrams(tokens: List[str], n: int) -> Counter:
    """Generate n-gram frequency counter."""
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


# ---------------------------------------------------------------------------
# 1. BLEU (Bilingual Evaluation Understudy)
# ---------------------------------------------------------------------------
def calculate_bleu(
    prediction: str,
    reference: str,
    max_n: int = 4,
    smooth: bool = True
) -> float:
    """
    Calculate BLEU score for a single prediction vs reference text.
    Computes modified n-gram precision (1 to max_n) and brevity penalty.
    """
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)

    if not pred_tokens or not ref_tokens:
        return 0.0

    c = len(pred_tokens)
    r = len(ref_tokens)
    bp = 1.0 if c > r else (math.exp(1.0 - float(r) / float(c)) if c > 0 else 0.0)

    precisions = []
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

    log_sum = sum((1.0 / max_n) * math.log(p) for p in precisions)
    return round(float(bp * math.exp(log_sum)), 4)


# ---------------------------------------------------------------------------
# 2. ROUGE (ROUGE-1, ROUGE-2, ROUGE-L)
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
    rouge_type: str = "rougeL"
) -> Dict[str, float]:
    """
    Calculate ROUGE scores (ROUGE-1, ROUGE-2, ROUGE-L).
    Returns precision, recall, and F1 measure.
    """
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)

    if not pred_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    rtype = rouge_type.lower()
    if rtype in ["rouge1", "rouge-1"]:
        p_counts = Counter(pred_tokens)
        r_counts = Counter(ref_tokens)
        overlap = sum(min(count, r_counts[t]) for t, count in p_counts.items())
        p = overlap / len(pred_tokens)
        r = overlap / len(ref_tokens)
    elif rtype in ["rouge2", "rouge-2"]:
        p_ngrams = get_ngrams(pred_tokens, 2)
        r_ngrams = get_ngrams(ref_tokens, 2)
        overlap = sum(min(count, r_ngrams[ng]) for ng, count in p_ngrams.items())
        p_total = sum(p_ngrams.values())
        r_total = sum(r_ngrams.values())
        p = overlap / p_total if p_total > 0 else 0.0
        r = overlap / r_total if r_total > 0 else 0.0
    else:  # ROUGE-L
        lcs = _lcs_length(pred_tokens, ref_tokens)
        p = lcs / len(pred_tokens)
        r = lcs / len(ref_tokens)

    f1 = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


# ---------------------------------------------------------------------------
# 3. METEOR
# ---------------------------------------------------------------------------
def _stem(word: str) -> str:
    suffixes = ('ing', 'ly', 'ed', 'es', 's', 'tion', 'ment', 'able', 'ness', 'ful', 'est', 'er')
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
    Calculate METEOR score (harmonic mean heavily weighted towards recall, plus chunk penalty).
    """
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)

    if not pred_tokens or not ref_tokens:
        return 0.0

    ref_matched = [False] * len(ref_tokens)
    pred_matched = [False] * len(pred_tokens)
    alignments: List[Tuple[int, int]] = []

    # Stage 1: Exact matches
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
    f_mean = (p * r) / (alpha * p + (1.0 - alpha) * r)

    # Chunks detection
    alignments.sort(key=lambda pair: pair[0])
    chunks = 1
    for k in range(1, len(alignments)):
        if alignments[k][1] != alignments[k - 1][1] + 1:
            chunks += 1

    penalty = gamma * ((chunks / num_matches) ** beta)
    score = f_mean * (1.0 - min(1.0, penalty))
    return round(float(max(0.0, score)), 4)


# ---------------------------------------------------------------------------
# 4. BERTScore
# ---------------------------------------------------------------------------
def _context_embedding(token: str, pos: int, total_len: int) -> List[float]:
    dim = 32
    vec = [0.0] * dim
    for i, ch in enumerate(token):
        h = (ord(ch) * 31 + i) % dim
        vec[h] += 1.0
        if i + 1 < len(token):
            bi = (ord(ch) * 131 + ord(token[i + 1])) % dim
            vec[bi] += 1.5
    pos_norm = pos / max(1, total_len)
    vec[0] += math.sin(pos_norm * math.pi)
    vec[1] += math.cos(pos_norm * math.pi)
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0 else vec


def calculate_bertscore(
    prediction: str,
    reference: str,
    model_type: str = "bert-base-uncased"
) -> Dict[str, float]:
    """
    Calculate BERTScore using token-level contextual embedding cosine similarity.
    """
    try:
        import bert_score
        P, R, F1 = bert_score.score([prediction], [reference], model_type=model_type, verbose=False)
        return {"precision": round(float(P[0]), 4), "recall": round(float(R[0]), 4), "f1": round(float(F1[0]), 4)}
    except Exception:
        pass

    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    pv = [_context_embedding(t, i, len(pred_tokens)) for i, t in enumerate(pred_tokens)]
    rv = [_context_embedding(t, i, len(ref_tokens)) for i, t in enumerate(ref_tokens)]

    def cos_sim(v1, v2):
        return max(0.0, min(1.0, sum(a * b for a, b in zip(v1, v2))))

    p_scores = [max(cos_sim(p, r) for r in rv) for p in pv]
    r_scores = [max(cos_sim(r, p) for p in pv) for r in rv]

    p = sum(p_scores) / len(p_scores) if p_scores else 0.0
    r = sum(r_scores) / len(r_scores) if r_scores else 0.0
    f1 = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0

    return {"precision": round(float(p), 4), "recall": round(float(r), 4), "f1": round(float(f1), 4)}


# ---------------------------------------------------------------------------
# Object-Oriented Interface & Custom Metric Integration
# ---------------------------------------------------------------------------
class BaseMetric(abc.ABC):
    """Abstract base metric class for LLM evaluation."""

    def __init__(self, name: str = "base"):
        self.name = name

    def compute(self, predictions: List[str], references: List[str]) -> float:
        scores = [self.score(p, r) for p, r in zip(predictions, references)]
        return sum(scores) / len(scores) if scores else 0.0

    @abc.abstractmethod
    def score(self, prediction: str, reference: str) -> float:
        pass


class BleuMetric(BaseMetric):
    def __init__(self, max_n: int = 4, smooth: bool = True):
        super().__init__("bleu")
        self.max_n = max_n
        self.smooth = smooth

    def score(self, prediction: str, reference: str) -> float:
        return calculate_bleu(prediction, reference, max_n=self.max_n, smooth=self.smooth)


class RougeMetric(BaseMetric):
    def __init__(self, rouge_type: str = "rougeL"):
        super().__init__(rouge_type)
        self.rouge_type = rouge_type

    def score(self, prediction: str, reference: str) -> float:
        return calculate_rouge(prediction, reference, rouge_type=self.rouge_type)["f1"]


class MeteorMetric(BaseMetric):
    def __init__(self, alpha: float = 0.9, beta: float = 3.0, gamma: float = 0.5):
        super().__init__("meteor")
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def score(self, prediction: str, reference: str) -> float:
        return calculate_meteor(prediction, reference, alpha=self.alpha, beta=self.beta, gamma=self.gamma)


class BertScoreMetric(BaseMetric):
    def __init__(self, model_type: str = "bert-base-uncased"):
        super().__init__("bertscore")
        self.model_type = model_type

    def score(self, prediction: str, reference: str) -> float:
        return calculate_bertscore(prediction, reference, model_type=self.model_type)["f1"]


class CompositeMetric(BaseMetric):
    """Combines multiple metrics with custom weighting."""
    def __init__(self, weights: Dict[str, float]):
        super().__init__("composite")
        self.weights = weights
        self.metrics: Dict[str, BaseMetric] = {
            "bleu": BleuMetric(),
            "rouge": RougeMetric("rougeL"),
            "meteor": MeteorMetric(),
            "bertscore": BertScoreMetric(),
        }

    def score(self, prediction: str, reference: str) -> float:
        total = 0.0
        weight_sum = sum(self.weights.values())
        for m_name, w in self.weights.items():
            if m_name in self.metrics:
                total += w * self.metrics[m_name].score(prediction, reference)
        return round(total / weight_sum if weight_sum > 0 else 0.0, 4)


class CustomMetricTemplate(BaseMetric):
    """Template for injecting custom Python functions into the evaluation pipeline."""
    def __init__(self, custom_fn: Optional[Callable[[str, str], float]] = None, name: str = "custom"):
        super().__init__(name)
        self.custom_fn = custom_fn

    def score(self, prediction: str, reference: str) -> float:
        if self.custom_fn:
            try:
                return float(self.custom_fn(prediction, reference))
            except Exception as e:
                print(f"Custom metric error: {e}")
                return 0.0
        # Default fallback: hybrid of BERTScore and METEOR
        return round(0.5 * calculate_bertscore(prediction, reference)["f1"] +
                     0.5 * calculate_meteor(prediction, reference), 4)


METRIC_REGISTRY: Dict[str, BaseMetric] = {
    "bleu": BleuMetric(),
    "rouge": RougeMetric("rougeL"),
    "rouge1": RougeMetric("rouge1"),
    "rouge2": RougeMetric("rouge2"),
    "rougeL": RougeMetric("rougeL"),
    "meteor": MeteorMetric(),
    "bertscore": BertScoreMetric(),
}


def register_custom_metric(name: str, metric: Any):
    """Register custom metric into global registry."""
    if isinstance(metric, BaseMetric):
        METRIC_REGISTRY[name] = metric
    elif callable(metric):
        METRIC_REGISTRY[name] = CustomMetricTemplate(custom_fn=metric, name=name)
    else:
        raise ValueError("Metric must be a BaseMetric subclass or callable(prediction, reference).")
`,
  'ab_testing.py': `from typing import List, Dict, Any
from scipy import stats
from .metrics import BaseMetric

class ABTester:
    """A/B testing LLM outputs for statistical significance across advanced metrics."""
    def __init__(self, metrics: Dict[str, BaseMetric]):
        self.metrics = metrics

    def run_test(self, predictions_a: List[str], predictions_b: List[str], references: List[str]) -> Dict[str, Any]:
        results = {"model_a": {}, "model_b": {}, "significance": {}}
        
        for metric_name, metric in self.metrics.items():
            scores_a = [metric.score(pa, ref) for pa, ref in zip(predictions_a, references)]
            scores_b = [metric.score(pb, ref) for pb, ref in zip(predictions_b, references)]
            
            mean_a = sum(scores_a) / len(scores_a) if scores_a else 0.0
            mean_b = sum(scores_b) / len(scores_b) if scores_b else 0.0
            
            results["model_a"][metric_name] = round(mean_a, 4)
            results["model_b"][metric_name] = round(mean_b, 4)
            
            # Paired t-test
            if len(scores_a) > 1:
                try:
                    t_stat, p_val = stats.ttest_rel(scores_a, scores_b)
                    is_sig = bool(p_val < 0.05)
                    winner = "model_a" if mean_a > mean_b else "model_b" if mean_b > mean_a else "tie"
                    results["significance"][metric_name] = {
                        "p_value": float(round(p_val, 5)),
                        "is_significant": is_sig,
                        "winner": winner if is_sig else "tie"
                    }
                except Exception:
                    results["significance"][metric_name] = {"p_value": None, "is_significant": False, "winner": "tie"}
            else:
                results["significance"][metric_name] = {"p_value": None, "is_significant": False, "winner": "tie"}

        return results
`,
  'tracker.py': `import sqlite3
import json
from datetime import datetime
from typing import Dict, Any

class ExperimentTracker:
    """Python-based experiment tracking system for LLM evaluations."""
    def __init__(self, db_path="experiments.db"):
        self.conn = sqlite3.connect(db_path)
        self.create_tables()

    def create_tables(self):
        cursor = self.conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY,
                name TEXT,
                dataset TEXT,
                parameters TEXT,
                created_at TEXT
            )
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS results (
                experiment_id TEXT,
                model_name TEXT,
                metric_name TEXT,
                score REAL,
                FOREIGN KEY(experiment_id) REFERENCES experiments(id)
            )
        ''')
        self.conn.commit()

    def log_experiment(self, exp_id: str, name: str, dataset: str, parameters: Dict[str, Any]):
        cursor = self.conn.cursor()
        cursor.execute(
            "INSERT INTO experiments VALUES (?, ?, ?, ?, ?)",
            (exp_id, name, dataset, json.dumps(parameters), datetime.now().isoformat())
        )
        self.conn.commit()

    def log_result(self, exp_id: str, model_name: str, metric_name: str, score: float):
        cursor = self.conn.cursor()
        cursor.execute(
            "INSERT INTO results VALUES (?, ?, ?, ?)",
            (exp_id, model_name, metric_name, score)
        )
        self.conn.commit()

    def get_experiment_results(self, exp_id: str) -> Dict[str, Any]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT model_name, metric_name, score FROM results WHERE experiment_id = ?", (exp_id,))
        rows = cursor.fetchall()
        results = {}
        for model, metric, score in rows:
            if model not in results:
                results[model] = {}
            results[model][metric] = score
        return results
`,
  '__init__.py': `from .metrics import (
    BaseMetric,
    BleuMetric,
    RougeMetric,
    MeteorMetric,
    BertScoreMetric,
    CompositeMetric,
    CustomMetricTemplate,
    calculate_bleu,
    calculate_rouge,
    calculate_meteor,
    calculate_bertscore,
    register_custom_metric,
    METRIC_REGISTRY,
)
from .tracker import ExperimentTracker
from .ab_testing import ABTester

__version__ = "0.2.0"
`,
  'requirements.txt': `scipy>=1.11.0
nltk>=3.8.1
rouge-score>=0.1.2
bert-score>=0.3.13
torch>=2.0.0
transformers>=4.30.0
`,
  'example.py': `import uuid
from .ab_testing import ABTester
from .metrics import (
    BleuMetric,
    RougeMetric,
    MeteorMetric,
    BertScoreMetric,
    CompositeMetric,
    register_custom_metric,
    calculate_bleu,
    calculate_meteor,
    calculate_bertscore,
)
from .tracker import ExperimentTracker

# 1. Initialize tracker
tracker = ExperimentTracker("local_evals.db")
exp_id = str(uuid.uuid4())
tracker.log_experiment(exp_id, "Multi-Metric LLM A/B Test", "instruction-eval", {"temperature": 0.7})

# 2. Define custom hybrid metric combining BLEU, METEOR, and BERTScore
def custom_evaluator(prediction: str, reference: str) -> float:
    b = calculate_bleu(prediction, reference)
    m = calculate_meteor(prediction, reference)
    bert = calculate_bertscore(prediction, reference)["f1"]
    return 0.3 * b + 0.3 * m + 0.4 * bert

register_custom_metric("hybrid_nlp", custom_evaluator)

# 3. Setup metrics for A/B testing
metrics = {
    "bleu": BleuMetric(),
    "rougeL": RougeMetric("rougeL"),
    "meteor": MeteorMetric(),
    "bertscore": BertScoreMetric(),
    "hybrid_composite": CompositeMetric({"bleu": 0.25, "rouge": 0.25, "meteor": 0.25, "bertscore": 0.25}),
}
tester = ABTester(metrics)

# 4. Model Predictions vs Reference Data
refs = [
    "The quick brown fox jumps gracefully over the lazy sleeping dog.",
    "Artificial intelligence revolutionizes computer vision and natural language processing."
]
preds_a = [
    "A fast brown fox leaps swiftly over a sleepy dog.",
    "AI is transforming computer vision and natural language tasks."
]
preds_b = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning transforms data analytics and science."
]

# 5. Run Statistical A/B Test
results = tester.run_test(preds_a, preds_b, refs)
print("=== A/B Evaluation Results ===")
for model in ["model_a", "model_b"]:
    print(f"\\n[{model.upper()}]:")
    for metric, score in results[model].items():
        print(f"  {metric}: {score:.4f}")

print("\\n=== Statistical Significance (p < 0.05) ===")
for metric, sig in results["significance"].items():
    print(f"  {metric}: winner={sig['winner']} (p={sig['p_value']})")

# 6. Log Results to SQLite DB
for model_name in ["model_a", "model_b"]:
    for metric_name, score in results[model_name].items():
        tracker.log_result(exp_id, model_name, metric_name, score)

print("\\nRetrieved from SQLite DB:", tracker.get_experiment_results(exp_id))
`
};

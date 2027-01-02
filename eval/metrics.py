"""Metrics and bootstrap intervals shared by the eval scripts."""

import math
import random
import re
from collections import Counter

import snowballstemmer

_stemmer = snowballstemmer.stemmer("english")
_WORD_RE = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+")
STOPWORDS = frozenset(
    "a an the and or of to in on at for by with from as is are was were be been being it its this that "
    "these those do does did has have had will would can could should may might must you your i we they "
    "he she them their there which who what when where how if then than so such into about per".split()
)


# Ranking


def recall_at(ranked, relevant, k):
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mrr_at(ranked, relevant, k):
    for i, doc_id in enumerate(ranked[:k]):
        if doc_id in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at(ranked, relevant, k):
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


# Intervals


def paired_bootstrap(a, b, iters=2000, seed=7):
    """95% interval for mean(b) - mean(a) over paired items."""
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(b[i] - a[i] for i in idx) / n)
    diffs.sort()
    return diffs[int(0.025 * iters)], diffs[int(0.975 * iters)]


def bootstrap_ci(values, stat=None, iters=2000, seed=7):
    """95% percentile interval for stat(values), the mean by default.
    Resamples where stat returns None are skipped."""
    stat = stat or (lambda xs: sum(xs) / len(xs))
    rng = random.Random(seed)
    n = len(values)
    out = []
    for _ in range(iters):
        value = stat([values[rng.randrange(n)] for _ in range(n)])
        if value is not None:
            out.append(value)
    if not out:
        return None
    out.sort()
    return out[int(0.025 * len(out))], out[min(int(0.975 * len(out)), len(out) - 1)]


def wilson_ci(hits, n, z=1.96):
    """95% Wilson interval for a proportion. Stays sensible at 0 or n hits."""
    if n == 0:
        return None
    p = hits / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _rounded(ci):
    return None if ci is None else [round(ci[0], 4), round(ci[1], 4)]


def rate(hits, n):
    return {"value": round(hits / n, 4) if n else None, "hits": hits, "n": n, "ci95": _rounded(wilson_ci(hits, n))}


def mean_ci(values):
    if not values:
        return {"value": None, "n": 0, "ci95": None}
    return {"value": round(sum(values) / len(values), 4), "n": len(values), "ci95": _rounded(bootstrap_ci(values))}


def percentile(values, q):
    if not values:
        return None
    return sorted(values)[int(q * (len(values) - 1))]


# Answer overlap


def content_tokens(text):
    """Lowercased, stemmed words and numbers without common stopwords."""
    words = [w.replace(",", "") for w in _WORD_RE.findall(text.lower())]
    kept = [w for w in words if w not in STOPWORDS] or words
    return _stemmer.stemWords(kept)


def token_overlap(candidate, reference):
    """Return (precision, recall, f1) of candidate tokens against the reference."""
    cand, ref = Counter(content_tokens(candidate)), Counter(content_tokens(reference))
    common = sum((cand & ref).values())
    if not common:
        return 0.0, 0.0, 0.0
    p, r = common / sum(cand.values()), common / sum(ref.values())
    return p, r, 2 * p * r / (p + r)


# Classification and agreement


def precision_recall(predicted, actual):
    tp = sum(1 for p, a in zip(predicted, actual) if p and a)
    return rate(tp, sum(1 for p in predicted if p)), rate(tp, sum(1 for a in actual if a))


def cohen_kappa(predicted, actual):
    n = len(actual)
    if not n:
        return None
    agree = sum(1 for p, a in zip(predicted, actual) if bool(p) == bool(a)) / n
    pp, pa = sum(map(bool, predicted)) / n, sum(map(bool, actual)) / n
    chance = pp * pa + (1 - pp) * (1 - pa)
    return 0.0 if chance == 1 else (agree - chance) / (1 - chance)


def balanced_accuracy(predicted, actual):
    pos = [bool(p) for p, a in zip(predicted, actual) if a]
    neg = [not p for p, a in zip(predicted, actual) if not a]
    if not pos or not neg:
        return None
    return (sum(pos) / len(pos) + sum(neg) / len(neg)) / 2


def auroc(scores, actual):
    """Probability that a positive item outscores a negative one. Ties count half."""
    pos = [s for s, a in zip(scores, actual) if a]
    neg = [s for s, a in zip(scores, actual) if not a]
    if not pos or not neg:
        return None
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def best_threshold(scores, actual):
    """Threshold (score >= t is positive) with the best balanced accuracy."""
    cuts = sorted(set(scores))
    cuts = [(x + y) / 2 for x, y in zip(cuts, cuts[1:])] or cuts
    return max(cuts, key=lambda t: balanced_accuracy([s >= t for s in scores], actual))

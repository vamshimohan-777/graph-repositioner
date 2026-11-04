"""Metrics for rare-positive ranking and for risk comparison.

AUROC is secondary here. With a base rate near 0.2%, a score with no disease knowledge already reaches about 0.8,
so average precision and hits at k come first, and reports print AUROC next to its floor.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from scipy.stats import mannwhitneyu, rankdata


def _fill(scores: np.ndarray) -> np.ndarray:
    """Unassessable scores rank below everything else, rather than being dropped."""
    values = np.asarray(scores, dtype=np.float64).copy()
    finite = values[np.isfinite(values)]
    floor = (finite.min() if len(finite) else 0.0) - 1.0
    values[~np.isfinite(values)] = floor
    return values


def _order(scores: np.ndarray, seed: int = 0) -> np.ndarray:
    """Descending order with seeded random tie-breaking, so ties neither help nor hurt."""
    values = _fill(scores)
    jitter = np.random.default_rng(seed).random(len(values))
    return np.lexsort((jitter, -values))


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based AUROC with mid-ranks for ties. NaN if either class is missing."""
    y = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(_fill(scores))
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(labels: np.ndarray, scores: np.ndarray, seed: int = 0) -> float:
    y = np.asarray(labels).astype(bool)
    if y.sum() == 0:
        return float("nan")
    ordered = y[_order(scores, seed)]
    hits = np.cumsum(ordered)
    positions = np.arange(1, len(ordered) + 1)
    return float((hits[ordered] / positions[ordered]).mean())


def hits_at(labels: np.ndarray, scores: np.ndarray, k: int, seed: int = 0) -> int:
    y = np.asarray(labels).astype(bool)
    return int(y[_order(scores, seed)[:k]].sum())


def enrichment_factor(labels: np.ndarray, scores: np.ndarray, fraction: float, seed: int = 0) -> float:
    """How much more common positives are in the top fraction than overall."""
    y = np.asarray(labels).astype(bool)
    if y.sum() == 0 or len(y) == 0:
        return float("nan")
    top = max(1, int(round(len(y) * fraction)))
    return float(y[_order(scores, seed)[:top]].mean() / y.mean())


def risk_ratio(flag: np.ndarray, labels: np.ndarray) -> dict:
    """Risk ratio of labels between flagged and unflagged rows, with a 95% confidence interval."""
    x = np.asarray(flag).astype(bool)
    y = np.asarray(labels).astype(bool)
    a, b = int((x & y).sum()), int((x & ~y).sum())
    c, d = int((~x & y).sum()), int((~x & ~y).sum())
    result = {"flag_positive": a, "flag_total": a + b, "other_positive": c, "other_total": c + d}
    if min(a, c) == 0 or a + b == 0 or c + d == 0:
        return {**result, "rr": None, "low": None, "high": None}
    rr = (a / (a + b)) / (c / (c + d))
    se = math.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d))
    return {
        **result,
        "rr": rr,
        "low": math.exp(math.log(rr) - 1.96 * se),
        "high": math.exp(math.log(rr) + 1.96 * se),
    }


def top_fraction_rr(labels: np.ndarray, scores: np.ndarray, fraction: float = 0.1) -> dict:
    """Risk ratio for the top fraction by score against the rest."""
    values = _fill(scores)
    if len(values) == 0:
        return risk_ratio(np.zeros(0, dtype=bool), np.zeros(0, dtype=bool))
    cut = np.quantile(values, 1 - fraction)
    return risk_ratio(values >= cut, labels)


def within_group_auroc(labels: np.ndarray, scores: np.ndarray, groups: Sequence[str]) -> dict:
    """Mean AUROC within each group that has both labels. This controls for base rates differing by group."""
    by_group: dict[str, list[int]] = {}
    for position, group in enumerate(groups):
        by_group.setdefault(group, []).append(position)
    y = np.asarray(labels).astype(bool)
    s = np.asarray(scores, dtype=np.float64)
    values = []
    for positions in by_group.values():
        chosen = np.array(positions)
        if 0 < y[chosen].sum() < len(chosen):
            values.append(auroc(y[chosen], s[chosen]))
    return {"mean": float(np.mean(values)) if values else None, "n_groups": len(values), "values": values}


def within_group_percentile(scores: np.ndarray, groups: Sequence) -> np.ndarray:
    """Rank within each group, as a share of the group. Used to remove calendar effects."""
    s = _fill(scores)
    out = np.zeros(len(s), dtype=np.float64)
    by_group: dict = {}
    for position, group in enumerate(groups):
        by_group.setdefault(group, []).append(position)
    for positions in by_group.values():
        chosen = np.array(positions)
        out[chosen] = rankdata(s[chosen]) / len(chosen)
    return out


def percentile_ranks(scores: np.ndarray) -> np.ndarray:
    """Share of candidates at or below each score. 1.0 is the top of the list."""
    s = _fill(scores)
    return rankdata(s, method="average") / max(len(s), 1)


def bootstrap_ci(
    statistic: Callable[[np.ndarray], float], n: int, samples: int = 200, seed: int = 17
) -> tuple[float | None, float | None]:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(samples):
        value = statistic(rng.integers(0, n, n))
        if value is not None and np.isfinite(value):
            values.append(value)
    if not values:
        return None, None
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def paired_bootstrap_difference(
    statistic: Callable[[np.ndarray, np.ndarray], float],
    labels: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    samples: int = 200,
    seed: int = 17,
) -> dict:
    """The difference statistic(a) - statistic(b), with a CI from resampling rows jointly."""
    y = np.asarray(labels).astype(bool)
    a, b = _fill(scores_a), _fill(scores_b)
    observed = statistic(y, a) - statistic(y, b)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(samples):
        pick = rng.integers(0, len(y), len(y))
        if 0 < y[pick].sum() < len(pick):
            differences.append(statistic(y[pick], a[pick]) - statistic(y[pick], b[pick]))
    if not differences:
        return {"difference": float(observed), "low": None, "high": None}
    return {
        "difference": float(observed),
        "low": float(np.percentile(differences, 2.5)),
        "high": float(np.percentile(differences, 97.5)),
    }


def hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    """Approximate standard error of an AUROC, used to state how wide a result's uncertainty is."""
    q1 = auc / (2 - auc)
    q2 = 2 * auc**2 / (1 + auc)
    variance = auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2)
    return math.sqrt(variance / (n_pos * n_neg))


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Adjusted p-values, in the original order."""
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    adjusted = np.empty(n)
    running = 1.0
    for rank in range(n - 1, -1, -1):
        running = min(running, p[order[rank]] * n / (rank + 1))
        adjusted[order[rank]] = running
    return adjusted.tolist()


def permutation_p_mean_percentile(
    percentiles: np.ndarray, n_candidates: int, samples: int = 10000, seed: int = 17
) -> float:
    """How often random drugs would have a mean percentile at least this high."""
    observed = float(np.mean(percentiles))
    k = len(percentiles)
    rng = np.random.default_rng(seed)
    draws = rng.integers(1, n_candidates + 1, size=(samples, k)) / n_candidates
    return float(((draws.mean(axis=1) >= observed).sum() + 1) / (samples + 1))


def mann_whitney_p(first: np.ndarray, second: np.ndarray) -> float | None:
    """One-sided test that first tends to exceed second."""
    if len(first) == 0 or len(second) == 0:
        return None
    return float(mannwhitneyu(first, second, alternative="greater").pvalue)


def cohen_kappa(first: Sequence[str], second: Sequence[str]) -> float | None:
    """Chance-corrected agreement between two annotators."""
    if not first or len(first) != len(second):
        return None
    labels = sorted(set(first) | set(second))
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    expected = sum((list(first).count(label) / n) * (list(second).count(label) / n) for label in labels)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)

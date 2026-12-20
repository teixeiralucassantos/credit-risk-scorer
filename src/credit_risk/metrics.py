"""Discrimination and stability metrics for credit risk models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

LAPLACE = 1e-6


def _validate(scores: Sequence[float], target: Sequence[int]) -> None:
    if len(scores) != len(target):
        raise ValueError(f"{len(scores)} scores but {len(target)} targets")
    if not scores:
        raise ValueError("cannot evaluate an empty sample")
    distinct = set(target)
    if not distinct <= {0, 1}:
        raise ValueError(f"target must be binary 0/1, found {sorted(distinct)}")
    if len(distinct) < 2:
        raise ValueError("target has a single class; discrimination is undefined")


def roc_auc(scores: Sequence[float], target: Sequence[int]) -> float:
    """Area under the ROC curve, computed from rank statistics.

    Uses the Mann-Whitney identity with average ranks for ties, which is exact
    and avoids building the curve. ``scores`` are probabilities of the bad
    outcome, so a higher score should mean higher risk.
    """
    _validate(scores, target)

    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    position = 0
    while position < len(order):
        end = position
        while end + 1 < len(order) and scores[order[end + 1]] == scores[order[position]]:
            end += 1
        average = (position + end) / 2 + 1  # ranks are 1-based
        for i in range(position, end + 1):
            ranks[order[i]] = average
        position = end + 1

    positives = sum(target)
    negatives = len(target) - positives
    rank_sum = sum(rank for rank, outcome in zip(ranks, target) if outcome == 1)
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def gini(scores: Sequence[float], target: Sequence[int]) -> float:
    """Gini coefficient: ``2 * AUC - 1``, the figure reported to regulators."""
    return 2 * roc_auc(scores, target) - 1


@dataclass(frozen=True)
class KSResult:
    """Kolmogorov-Smirnov separation and the threshold where it peaks."""

    statistic: float
    threshold: float


def kolmogorov_smirnov(scores: Sequence[float], target: Sequence[int]) -> KSResult:
    """Largest gap between the cumulative good and bad distributions.

    KS answers a question AUC does not: at which cut-off does the model
    separate best? That cut-off is what an approval policy is built on.
    """
    _validate(scores, target)

    paired = sorted(zip(scores, target), key=lambda pair: pair[0])
    total_bad = sum(target)
    total_good = len(target) - total_bad

    cumulative_bad = cumulative_good = 0
    best_statistic = 0.0
    best_threshold = paired[0][0]

    for index, (score, outcome) in enumerate(paired):
        if outcome == 1:
            cumulative_bad += 1
        else:
            cumulative_good += 1
        # Only evaluate at the end of a tied run; splitting ties is meaningless.
        if index + 1 < len(paired) and paired[index + 1][0] == score:
            continue
        separation = abs(cumulative_bad / total_bad - cumulative_good / total_good)
        if separation > best_statistic:
            best_statistic = separation
            best_threshold = score

    return KSResult(statistic=best_statistic, threshold=best_threshold)


@dataclass(frozen=True)
class LiftRow:
    decile: int
    total: int
    bad: int
    bad_rate: float
    cumulative_bad_rate: float
    lift: float
    capture_rate: float


def lift_table(
    scores: Sequence[float], target: Sequence[int], *, groups: int = 10
) -> list[LiftRow]:
    """Bad rate and lift per score decile, riskiest first.

    This is the table a credit committee actually reads: how much of the total
    loss sits in the worst 10% of applicants.
    """
    _validate(scores, target)
    if groups < 2:
        raise ValueError(f"need at least 2 groups, got {groups}")

    paired = sorted(zip(scores, target), key=lambda pair: -pair[0])
    overall_rate = sum(target) / len(target)
    total_bad = sum(target)

    rows: list[LiftRow] = []
    cumulative_total = cumulative_bad = 0

    for index in range(groups):
        start = index * len(paired) // groups
        end = (index + 1) * len(paired) // groups
        chunk = paired[start:end]
        if not chunk:
            continue

        bad = sum(outcome for _, outcome in chunk)
        cumulative_total += len(chunk)
        cumulative_bad += bad
        bad_rate = bad / len(chunk)

        rows.append(
            LiftRow(
                decile=index + 1,
                total=len(chunk),
                bad=bad,
                bad_rate=bad_rate,
                cumulative_bad_rate=cumulative_bad / cumulative_total,
                lift=bad_rate / overall_rate if overall_rate else 0.0,
                capture_rate=cumulative_bad / total_bad if total_bad else 0.0,
            )
        )
    return rows


def population_stability_index(
    expected: Sequence[float], actual: Sequence[float], *, groups: int = 10
) -> float:
    """PSI between a reference and a current score distribution.

    Bins come from the expected distribution's quantiles, so the comparison
    measures drift in the new population rather than re-cutting both. Rule of
    thumb: below 0.1 stable, 0.1 to 0.25 shifting, above 0.25 recalibrate.
    """
    if not expected or not actual:
        raise ValueError("both distributions must be non-empty")
    if groups < 2:
        raise ValueError(f"need at least 2 groups, got {groups}")

    reference = sorted(expected)
    edges = [
        reference[min(int(i * len(reference) / groups), len(reference) - 1)]
        for i in range(1, groups)
    ]
    edges = sorted(set(edges))

    def proportions(sample: Sequence[float]) -> list[float]:
        counts = [0] * (len(edges) + 1)
        for value in sample:
            placed = len(edges)
            for i, edge in enumerate(edges):
                if value < edge:
                    placed = i
                    break
            counts[placed] += 1
        return [count / len(sample) for count in counts]

    expected_proportions = proportions(expected)
    actual_proportions = proportions(actual)

    import math

    index = 0.0
    for e, a in zip(expected_proportions, actual_proportions):
        e = max(e, LAPLACE)
        a = max(a, LAPLACE)
        index += (a - e) * math.log(a / e)
    return index


def format_lift_table(rows: Sequence[LiftRow]) -> str:
    header = (
        f"{'decile':>7}{'total':>8}{'bad':>7}{'bad rate':>11}"
        f"{'lift':>8}{'capture':>10}"
    )
    out = [header, "-" * len(header)]
    for row in rows:
        out.append(
            f"{row.decile:>7}{row.total:>8}{row.bad:>7}{row.bad_rate:>11.3f}"
            f"{row.lift:>8.2f}{row.capture_rate:>10.3f}"
        )
    return "\n".join(out)

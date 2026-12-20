"""Weight of Evidence and Information Value.

WOE re-expresses each bin as the log ratio of good to bad borrowers, putting
every predictor on one additive, monotonic scale. Information Value then
summarises how much a whole predictor separates the two populations, which is
how features are selected for a scorecard.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .binning import MISSING, Binner

# Added to zero cells so the logarithm stays finite. A bin with no bads would
# otherwise produce infinite evidence from what may be a handful of accounts.
LAPLACE = 0.5


@dataclass(frozen=True)
class BinStatistics:
    """Counts and derived evidence for a single bin."""

    label: str
    total: int
    bad: int
    good: int
    bad_rate: float
    distribution_good: float
    distribution_bad: float
    woe: float
    information_value: float


@dataclass(frozen=True)
class PredictorStatistics:
    """WOE table for one predictor plus its total Information Value."""

    name: str
    bins: tuple[BinStatistics, ...]
    information_value: float

    @property
    def strength(self) -> str:
        """Conventional IV bands used in credit scoring practice.

        An IV above 0.5 is reported as 'suspicious' rather than 'excellent':
        in production it almost always means target leakage.
        """
        iv = self.information_value
        if iv < 0.02:
            return "useless"
        if iv < 0.1:
            return "weak"
        if iv < 0.3:
            return "medium"
        if iv < 0.5:
            return "strong"
        return "suspicious"

    def woe_of(self, assignment: int | str) -> float:
        """WOE for a bin assignment, by position; missing maps to its own bin."""
        key = "missing" if assignment == MISSING else None
        for stats in self.bins:
            if key == "missing" and stats.label == "missing":
                return stats.woe
        if key == "missing":
            return 0.0
        ordered = [s for s in self.bins if s.label != "missing"]
        index = int(assignment)
        if 0 <= index < len(ordered):
            return ordered[index].woe
        return 0.0


def _validate_target(target: Sequence[int]) -> None:
    distinct = set(target)
    if not distinct <= {0, 1}:
        raise ValueError(f"target must be binary 0/1, found {sorted(distinct)}")
    if len(distinct) < 2:
        raise ValueError("target has a single class; WOE needs both outcomes")


def compute_woe(
    assignments: Sequence[int | str],
    target: Sequence[int],
    *,
    name: str = "predictor",
    labels: dict[int | str, str] | None = None,
) -> PredictorStatistics:
    """Build the WOE table for an already-binned predictor.

    ``target`` uses 1 for the bad outcome (default) and 0 for good.
    """
    if len(assignments) != len(target):
        raise ValueError(f"{len(assignments)} assignments but {len(target)} targets")
    if not assignments:
        raise ValueError("cannot compute WOE on an empty sample")
    _validate_target(target)

    grouped: dict[int | str, list[int]] = {}
    for assignment, outcome in zip(assignments, target):
        grouped.setdefault(assignment, []).append(outcome)

    total_bad = sum(target)
    total_good = len(target) - total_bad

    def sort_key(key: int | str) -> tuple[int, float]:
        return (1, 0.0) if key == MISSING else (0, float(key))

    rows: list[BinStatistics] = []
    information_value = 0.0

    for key in sorted(grouped, key=sort_key):
        outcomes = grouped[key]
        bad = sum(outcomes)
        good = len(outcomes) - bad

        distribution_bad = (bad + LAPLACE) / (total_bad + LAPLACE * len(grouped))
        distribution_good = (good + LAPLACE) / (total_good + LAPLACE * len(grouped))

        woe = math.log(distribution_good / distribution_bad)
        contribution = (distribution_good - distribution_bad) * woe
        information_value += contribution

        default_label = "missing" if key == MISSING else str(key)
        rows.append(
            BinStatistics(
                label=(labels or {}).get(key, default_label),
                total=len(outcomes),
                bad=bad,
                good=good,
                bad_rate=bad / len(outcomes) if outcomes else 0.0,
                distribution_good=distribution_good,
                distribution_bad=distribution_bad,
                woe=woe,
                information_value=contribution,
            )
        )

    return PredictorStatistics(
        name=name, bins=tuple(rows), information_value=information_value
    )


def analyse_predictor(
    values: Sequence[float | None],
    target: Sequence[int],
    *,
    name: str = "predictor",
    binner: Binner | None = None,
) -> PredictorStatistics:
    """Bin a raw numeric predictor and return its WOE table in one step."""
    binner = binner or Binner(strategy="monotonic")
    binner.fit(values, target)
    assignments = binner.transform_many(values)
    labels = {a: binner.label_of(a) for a in set(assignments)}
    return compute_woe(assignments, target, name=name, labels=labels)


def rank_predictors(
    predictors: dict[str, Sequence[float | None]],
    target: Sequence[int],
    *,
    binner_factory=None,
) -> list[PredictorStatistics]:
    """Analyse every predictor and order them by Information Value, best first."""
    results = []
    for name, values in predictors.items():
        factory = binner_factory or (lambda: Binner(strategy="monotonic"))
        results.append(analyse_predictor(values, target, name=name, binner=factory()))
    results.sort(key=lambda stats: stats.information_value, reverse=True)
    return results


def format_woe_table(stats: PredictorStatistics) -> str:
    """Render a WOE table as aligned text for a model review document."""
    header = (
        f"{stats.name}  (IV = {stats.information_value:.4f}, {stats.strength})\n"
        f"{'bin':<20}{'total':>8}{'bad':>7}{'bad rate':>11}{'WOE':>9}{'IV':>9}"
    )
    rows = [header, "-" * 64]
    for b in stats.bins:
        rows.append(
            f"{b.label:<20}{b.total:>8}{b.bad:>7}{b.bad_rate:>11.3f}"
            f"{b.woe:>9.3f}{b.information_value:>9.4f}"
        )
    return "\n".join(rows)

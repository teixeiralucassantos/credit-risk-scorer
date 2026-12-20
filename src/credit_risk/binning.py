"""Discretisation of numeric predictors against a binary outcome.

Credit scorecards are built on binned predictors rather than raw values: bins
absorb outliers, expose non-monotonic relationships and let a single model
handle missing data as its own category. The binning strategy decides how much
signal survives, so three are offered explicitly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

Strategy = Literal["equal_width", "equal_frequency", "monotonic"]

# Sentinel bin label for absent values. Missing data in credit applications is
# itself predictive, so it is kept as a category instead of being imputed.
MISSING = "__missing__"


@dataclass(frozen=True)
class Bin:
    """One interval of a binned predictor."""

    index: int
    lower: float
    upper: float
    label: str

    def contains(self, value: float) -> bool:
        """Half-open interval ``[lower, upper)``; the last bin includes its top."""
        if self.upper == float("inf"):
            return value >= self.lower
        return self.lower <= value < self.upper


def _unique_sorted(values: Sequence[float]) -> list[float]:
    return sorted(set(values))


def _format_label(lower: float, upper: float) -> str:
    low = "-inf" if lower == float("-inf") else f"{lower:g}"
    high = "inf" if upper == float("inf") else f"{upper:g}"
    return f"[{low}, {high})"


def _bins_from_edges(edges: Sequence[float]) -> list[Bin]:
    """Build bins from interior cut points, extending to +/- infinity."""
    bounds = [float("-inf"), *edges, float("inf")]
    return [
        Bin(index=i, lower=bounds[i], upper=bounds[i + 1],
            label=_format_label(bounds[i], bounds[i + 1]))
        for i in range(len(bounds) - 1)
    ]


def equal_width_edges(values: Sequence[float], bins: int) -> list[float]:
    """Cut points splitting the observed range into ``bins`` equal intervals."""
    present = [v for v in values if v is not None]
    if not present:
        return []
    low, high = min(present), max(present)
    if low == high:
        return []
    step = (high - low) / bins
    return [low + step * i for i in range(1, bins)]


def equal_frequency_edges(values: Sequence[float], bins: int) -> list[float]:
    """Cut points placing roughly equal counts in each bin.

    Ties are not split: a value that spans a boundary stays whole, so fewer
    bins than requested may come back. Splitting ties would put identical
    applicants in different risk grades.
    """
    present = sorted(v for v in values if v is not None)
    if not present:
        return []

    edges: list[float] = []
    for i in range(1, bins):
        position = int(round(i * len(present) / bins))
        position = min(max(position, 0), len(present) - 1)
        candidate = present[position]
        if edges and candidate <= edges[-1]:
            continue
        if candidate <= present[0]:
            continue
        edges.append(candidate)
    return edges


def monotonic_edges(
    values: Sequence[float],
    target: Sequence[int],
    *,
    max_bins: int = 10,
    min_samples: int = 20,
) -> list[float]:
    """Cut points whose bad rate increases or decreases monotonically.

    Starts from equal-frequency bins and merges neighbours that violate the
    trend. A monotonic predictor is what makes a scorecard defensible to a
    credit committee: "more delinquencies means fewer points" must hold
    everywhere, not on average.
    """
    present = [(v, t) for v, t in zip(values, target) if v is not None]
    if len(present) < 2 * min_samples:
        return []

    edges = equal_frequency_edges([v for v, _ in present], max_bins)
    if not edges:
        return []

    def grouped(cuts: Sequence[float]) -> list[list[tuple[float, int]]]:
        groups: list[list[tuple[float, int]]] = [[] for _ in range(len(cuts) + 1)]
        for value, outcome in present:
            placed = len(cuts)
            for i, cut in enumerate(cuts):
                if value < cut:
                    placed = i
                    break
            groups[placed].append((value, outcome))
        return groups

    def bad_rates(groups: Sequence[Sequence[tuple[float, int]]]) -> list[float]:
        return [
            (sum(t for _, t in g) / len(g)) if g else 0.0
            for g in groups
        ]

    # Decide the intended direction from the overall correlation sign.
    groups = grouped(edges)
    rates = bad_rates(groups)
    non_empty = [r for r, g in zip(rates, groups) if g]
    increasing = len(non_empty) < 2 or non_empty[-1] >= non_empty[0]

    while len(edges) > 0:
        groups = grouped(edges)
        rates = bad_rates(groups)

        violation = None
        for i in range(len(groups) - 1):
            too_small = len(groups[i]) < min_samples or len(groups[i + 1]) < min_samples
            wrong_way = (
                rates[i + 1] < rates[i] if increasing else rates[i + 1] > rates[i]
            )
            if too_small or wrong_way:
                violation = i
                break

        if violation is None:
            break
        edges.pop(violation)

    return edges


class Binner:
    """Fit cut points for one predictor, then assign values to bins.

    >>> binner = Binner(strategy="equal_width", bins=2).fit([0, 1, 2, 3, 4])
    >>> binner.transform(1)
    0
    >>> binner.transform(None)
    '__missing__'
    """

    def __init__(
        self,
        *,
        strategy: Strategy = "equal_frequency",
        bins: int = 5,
        min_samples: int = 20,
    ) -> None:
        if bins < 2:
            raise ValueError(f"need at least 2 bins, got {bins}")
        if strategy not in ("equal_width", "equal_frequency", "monotonic"):
            raise ValueError(f"unknown strategy: {strategy}")
        self.strategy: Strategy = strategy
        self.bins = bins
        self.min_samples = min_samples
        self.edges_: list[float] = []
        self.bins_: list[Bin] = []
        self._fitted = False

    def fit(
        self, values: Sequence[float | None], target: Sequence[int] | None = None
    ) -> "Binner":
        """Compute cut points. ``monotonic`` requires ``target``."""
        if self.strategy == "monotonic":
            if target is None:
                raise ValueError("monotonic binning needs the target vector")
            self.edges_ = monotonic_edges(
                values, target, max_bins=self.bins, min_samples=self.min_samples
            )
        elif self.strategy == "equal_width":
            self.edges_ = equal_width_edges(values, self.bins)
        else:
            self.edges_ = equal_frequency_edges(values, self.bins)

        self.bins_ = _bins_from_edges(self.edges_)
        self._fitted = True
        return self

    def transform(self, value: float | None) -> int | str:
        """Bin index for ``value``, or :data:`MISSING` when it is absent."""
        if not self._fitted:
            raise RuntimeError("call fit() before transform()")
        if value is None:
            return MISSING
        for b in self.bins_:
            if b.contains(value):
                return b.index
        return self.bins_[-1].index

    def transform_many(self, values: Sequence[float | None]) -> list[int | str]:
        return [self.transform(v) for v in values]

    def label_of(self, assignment: int | str) -> str:
        if assignment == MISSING:
            return "missing"
        return self.bins_[int(assignment)].label

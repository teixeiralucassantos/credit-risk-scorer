"""Scorecard construction: WOE features, logistic fit, points mapping."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .binning import Binner
from .woe import PredictorStatistics, analyse_predictor


@dataclass(frozen=True)
class ScalingParameters:
    """Maps model log-odds onto the integer point scale lenders read.

    ``base_points`` at ``base_odds``, with ``pdo`` points added each time the
    odds of being good double. A 600/50:1/20 card is the common convention.
    """

    base_points: float = 600.0
    base_odds: float = 50.0
    pdo: float = 20.0

    @property
    def factor(self) -> float:
        return self.pdo / math.log(2)

    @property
    def offset(self) -> float:
        return self.base_points - self.factor * math.log(self.base_odds)


class LogisticModel:
    """Binary logistic regression fitted by gradient descent.

    Deliberately small: a scorecard has a handful of WOE features, so a plain
    full-batch gradient descent converges in a second and keeps the package
    free of numeric dependencies.
    """

    def __init__(
        self,
        *,
        learning_rate: float = 0.1,
        iterations: int = 2000,
        l2: float = 0.0,
        tolerance: float = 1e-8,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if iterations < 1:
            raise ValueError("iterations must be at least 1")
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.l2 = l2
        self.tolerance = tolerance
        self.weights: list[float] = []
        self.intercept: float = 0.0
        self.iterations_run: int = 0

    @staticmethod
    def _sigmoid(z: float) -> float:
        # Split by sign to keep exp() from overflowing on large magnitudes.
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        exponent = math.exp(z)
        return exponent / (1.0 + exponent)

    def fit(self, rows: Sequence[Sequence[float]], target: Sequence[int]) -> "LogisticModel":
        if len(rows) != len(target):
            raise ValueError(f"{len(rows)} rows but {len(target)} targets")
        if not rows:
            raise ValueError("cannot fit an empty design matrix")

        width = len(rows[0])
        if any(len(row) != width for row in rows):
            raise ValueError("all rows must have the same number of features")

        self.weights = [0.0] * width
        self.intercept = 0.0
        previous_loss = float("inf")

        for iteration in range(1, self.iterations + 1):
            gradient = [0.0] * width
            intercept_gradient = 0.0
            loss = 0.0

            for row, outcome in zip(rows, target):
                z = self.intercept + sum(w * x for w, x in zip(self.weights, row))
                prediction = self._sigmoid(z)
                error = prediction - outcome

                intercept_gradient += error
                for j, x in enumerate(row):
                    gradient[j] += error * x

                probability = min(max(prediction, 1e-12), 1 - 1e-12)
                loss -= outcome * math.log(probability) + (1 - outcome) * math.log(1 - probability)

            n = len(rows)
            loss /= n
            self.intercept -= self.learning_rate * intercept_gradient / n
            for j in range(width):
                penalty = self.l2 * self.weights[j]
                self.weights[j] -= self.learning_rate * (gradient[j] / n + penalty)

            self.iterations_run = iteration
            if abs(previous_loss - loss) < self.tolerance:
                break
            previous_loss = loss

        return self

    def predict_proba(self, row: Sequence[float]) -> float:
        """Probability of the bad outcome."""
        if not self.weights:
            raise RuntimeError("call fit() before predicting")
        z = self.intercept + sum(w * x for w, x in zip(self.weights, row))
        return self._sigmoid(z)

    def log_odds(self, row: Sequence[float]) -> float:
        if not self.weights:
            raise RuntimeError("call fit() before predicting")
        return self.intercept + sum(w * x for w, x in zip(self.weights, row))


class Scorecard:
    """End-to-end credit scorecard over numeric predictors.

    >>> card = Scorecard(["income"])
    >>> card.fit({"income": [1, 2, 3, 4] * 10}, [1, 1, 0, 0] * 10)   # doctest: +ELLIPSIS
    <...Scorecard object at ...>
    >>> 300 <= card.score({"income": 4}) <= 900
    True
    """

    def __init__(
        self,
        predictors: Sequence[str],
        *,
        scaling: ScalingParameters | None = None,
        min_information_value: float = 0.02,
    ) -> None:
        if not predictors:
            raise ValueError("a scorecard needs at least one predictor")
        self.predictors = list(predictors)
        self.scaling = scaling or ScalingParameters()
        self.min_information_value = min_information_value

        self.statistics_: dict[str, PredictorStatistics] = {}
        self.binners_: dict[str, Binner] = {}
        self.selected_: list[str] = []
        self.model_: LogisticModel | None = None

    def fit(
        self,
        data: dict[str, Sequence[float | None]],
        target: Sequence[int],
        *,
        binner_factory=None,
        model: LogisticModel | None = None,
    ) -> "Scorecard":
        """Bin each predictor, drop weak ones by IV, then fit on WOE values."""
        missing = [name for name in self.predictors if name not in data]
        if missing:
            raise KeyError(f"predictors absent from data: {missing}")

        for name in self.predictors:
            factory = binner_factory or (lambda: Binner(strategy="monotonic"))
            binner = factory()
            stats = analyse_predictor(data[name], target, name=name, binner=binner)
            self.statistics_[name] = stats
            self.binners_[name] = binner

        self.selected_ = [
            name
            for name in self.predictors
            if self.statistics_[name].information_value >= self.min_information_value
        ]
        if not self.selected_:
            raise ValueError(
                "no predictor reached min_information_value="
                f"{self.min_information_value}; the features carry no signal"
            )

        sample_size = len(target)
        rows = [
            self._woe_row({name: data[name][i] for name in self.selected_})
            for i in range(sample_size)
        ]
        self.model_ = (model or LogisticModel()).fit(rows, target)
        return self

    def _woe_row(self, record: dict[str, float | None]) -> list[float]:
        row = []
        for name in self.selected_:
            assignment = self.binners_[name].transform(record.get(name))
            row.append(self.statistics_[name].woe_of(assignment))
        return row

    def probability(self, record: dict[str, float | None]) -> float:
        """Probability that this applicant goes bad."""
        if self.model_ is None:
            raise RuntimeError("call fit() before scoring")
        return self.model_.predict_proba(self._woe_row(record))

    def score(self, record: dict[str, float | None]) -> int:
        """Integer scorecard points; higher means lower risk."""
        if self.model_ is None:
            raise RuntimeError("call fit() before scoring")
        # The model predicts bad, the card rewards good, hence the negation.
        good_log_odds = -self.model_.log_odds(self._woe_row(record))
        points = self.scaling.offset + self.scaling.factor * good_log_odds
        return int(round(points))

    def score_many(self, records: Sequence[dict[str, float | None]]) -> list[int]:
        return [self.score(record) for record in records]

    def report(self) -> str:
        """Human-readable summary of binning, IV and selection decisions."""
        from .woe import format_woe_table

        sections = []
        for name in self.predictors:
            stats = self.statistics_[name]
            status = "selected" if name in self.selected_ else "dropped (low IV)"
            sections.append(f"{format_woe_table(stats)}\n  -> {status}")
        return "\n\n".join(sections)

    def to_dict(self) -> dict:
        if self.model_ is None:
            raise RuntimeError("fit the scorecard before exporting it")
        return {
            "predictors": self.predictors,
            "selected": self.selected_,
            "scaling": {
                "base_points": self.scaling.base_points,
                "base_odds": self.scaling.base_odds,
                "pdo": self.scaling.pdo,
            },
            "information_value": {
                name: stats.information_value for name, stats in self.statistics_.items()
            },
            "weights": self.model_.weights,
            "intercept": self.model_.intercept,
        }

    def save_report(self, path: str | Path) -> None:
        Path(path).write_text(
            self.report() + "\n\n" + json.dumps(self.to_dict(), indent=2),
            encoding="utf-8",
        )

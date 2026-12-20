"""credit-risk-scorer: build and validate credit scorecards in pure Python.

Covers the full scorecard workflow — monotonic binning, Weight of Evidence,
Information Value selection, a logistic fit, the points scaling lenders use,
and the discrimination and stability metrics that validate the result.
"""

from .binning import MISSING, Bin, Binner, equal_frequency_edges, equal_width_edges, monotonic_edges
from .metrics import (
    KSResult,
    LiftRow,
    format_lift_table,
    gini,
    kolmogorov_smirnov,
    lift_table,
    population_stability_index,
    roc_auc,
)
from .scorecard import LogisticModel, ScalingParameters, Scorecard
from .woe import (
    BinStatistics,
    PredictorStatistics,
    analyse_predictor,
    compute_woe,
    format_woe_table,
    rank_predictors,
)

__version__ = "0.1.0"

__all__ = [
    "MISSING",
    "Bin",
    "BinStatistics",
    "Binner",
    "KSResult",
    "LiftRow",
    "LogisticModel",
    "PredictorStatistics",
    "ScalingParameters",
    "Scorecard",
    "analyse_predictor",
    "compute_woe",
    "equal_frequency_edges",
    "equal_width_edges",
    "format_lift_table",
    "format_woe_table",
    "gini",
    "kolmogorov_smirnov",
    "lift_table",
    "monotonic_edges",
    "population_stability_index",
    "rank_predictors",
    "roc_auc",
]

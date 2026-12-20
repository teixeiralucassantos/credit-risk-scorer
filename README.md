# credit-risk-scorer

Build and validate credit scorecards in pure Python — monotonic binning,
Weight of Evidence, Information Value selection, a logistic fit, the points
scaling lenders read, and the validation metrics a credit committee asks for.

## Problem

A credit scorecard is not just a classifier. It has to be *explainable*: every
predictor binned into intervals, every interval carrying a defensible number of
points, and the relationship between risk and points monotonic so that "worse
utilisation always means fewer points" holds everywhere rather than on average.

General-purpose ML libraries give you the classifier but none of that
machinery. This package is the scorecard workflow itself, with no numeric
dependencies, so it runs in any environment and every step can be read.

## What it does

- **Three binning strategies** — equal width, equal frequency, and *monotonic*,
  which merges neighbouring bins until the bad rate moves in one direction and
  every bin holds a minimum number of accounts.
- **Missing data as a category.** Absent values become their own bin instead of
  being imputed, because a blank field in a credit application is itself
  predictive.
- **Weight of Evidence and Information Value**, with Laplace smoothing so a bin
  containing no bads produces finite evidence rather than infinity.
- **Honest IV bands.** An IV above 0.5 is reported as `suspicious`, not
  `excellent` — in production that almost always means target leakage.
- **Logistic regression** fitted by gradient descent, with a sign-split sigmoid
  so extreme inputs cannot overflow, L2 regularisation and early stopping.
- **Points scaling** via base points / base odds / PDO, where doubling the odds
  of being good adds exactly PDO points.
- **Validation metrics** — ROC AUC from exact rank statistics with tie
  correction, Gini, the Kolmogorov-Smirnov statistic *and the threshold where
  it peaks*, a decile lift table with capture rates, and the Population
  Stability Index for monitoring drift after deployment.

## Install

```bash
pip install -e ".[dev]"
```

Requires Python 3.10+. No runtime dependencies.

## Usage

```python
from credit_risk import Binner, Scorecard

data = {"income": [...], "utilisation": [...], "noise": [...]}
target = [...]   # 1 = bad, 0 = good

card = Scorecard(["income", "utilisation", "noise"])
card.fit(data, target, binner_factory=lambda: Binner(strategy="monotonic", bins=5))

card.selected_                                      # weak predictors dropped by IV
card.score({"income": 4000, "utilisation": 0.30})   # 826
card.score({"income": 1100, "utilisation": 0.95})   #  97
card.probability({"income": 1100, "utilisation": 0.95})
```

`card.report()` prints the binning and evidence behind every decision:

```
income  (IV = 0.8346, strong)
bin                    total    bad   bad rate      WOE       IV
----------------------------------------------------------------
[-inf, 1300)             120    120      1.000   -6.172   3.6649
[1300, 3550)             120     80      0.667   -1.374   0.4079
[3550, inf)              360      0      0.000    4.798   1.4245
  -> selected
```

### Validating the model

```python
from credit_risk import gini, kolmogorov_smirnov, lift_table, format_lift_table

probabilities = [card.probability(record) for record in records]

gini(probabilities, target)                  # 0.9983
kolmogorov_smirnov(probabilities, target)    # KSResult(statistic=0.985, threshold=0.0062)
print(format_lift_table(lift_table(probabilities, target, groups=5)))
```

```
 decile   total    bad   bad rate    lift   capture
---------------------------------------------------
      1     120    120      1.000    3.00     0.600
      2     120     80      0.667    2.00     1.000
      3     120      0      0.000    0.00     1.000
```

### Monitoring drift

```python
from credit_risk import population_stability_index

psi = population_stability_index(scores_at_build, scores_this_month)
# < 0.10 stable | 0.10-0.25 shifting | > 0.25 recalibrate
```

### Screening predictors before modelling

```python
from credit_risk import rank_predictors, format_woe_table

for stats in rank_predictors(candidate_columns, target):
    print(stats.name, round(stats.information_value, 4), stats.strength)
```

## Architecture

| Module         | Responsibility                                                   |
| -------------- | ---------------------------------------------------------------- |
| `binning.py`   | Cut-point search (equal width / frequency / monotonic), bin assignment, missing-value category. |
| `woe.py`       | WOE and IV tables, strength bands, predictor ranking, text reports. |
| `scorecard.py` | Logistic regression, points scaling, end-to-end `Scorecard`, export. |
| `metrics.py`   | AUC, Gini, KS, lift table, PSI, formatting.                        |

```
src/credit_risk/
    __init__.py   binning.py   woe.py   scorecard.py   metrics.py
tests/
    test_binning.py   test_woe.py   test_scorecard.py   test_metrics.py
```

## Tests

```bash
pytest
```

79 tests covering the properties that matter: monotonic binning actually
producing a monotonic bad rate, ties never being split across a cut point, WOE
staying finite when a bin has zero bads, AUC returning exactly 0.5 when every
score is tied, KS reporting the threshold and not only the statistic, the
sigmoid surviving an input of 1e6, PDO scaling adding exactly its points when
odds double, and `fit` refusing to proceed when no predictor clears the IV floor.

## Known limitations

- **Numeric predictors only.** Categorical columns must be encoded to numbers
  (or binned externally) before being passed in.
- **Gradient descent, not IRLS.** Convergence is adequate for the handful of
  WOE features a scorecard uses, but it is slower and less precise than the
  Newton-Raphson fit a statistical package would apply.
- **Points are not clipped.** On near-separable data the log-odds are extreme
  and points can fall outside the conventional 300-850 range; clamp them in
  your policy layer if the scale must be fixed.
- **No reject inference.** The model is fitted on accepted applicants only, so
  it inherits that selection bias — as every through-the-door scorecard does
  unless reject inference is applied separately.
- **Single-threaded and in-memory.** Comfortable to a few hundred thousand
  rows; beyond that use a vectorised implementation.
- **IV bands are convention, not law.** The thresholds are the ones used in
  practice, but they are rules of thumb and portfolio-dependent.

## License

MIT — see [LICENSE](LICENSE).

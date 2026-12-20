import math

import pytest

from credit_risk.binning import MISSING, Binner
from credit_risk.woe import analyse_predictor, compute_woe, format_woe_table, rank_predictors


class TestComputeWOE:
    def test_separating_predictor_gets_opposite_signs(self):
        assignments = [0] * 50 + [1] * 50
        target = [1] * 50 + [0] * 50       # bin 0 all bad, bin 1 all good
        stats = compute_woe(assignments, target)
        assert stats.bins[0].woe < 0 < stats.bins[1].woe

    def test_useless_predictor_has_near_zero_iv(self):
        # Each bin carries the same 50% bad rate, so knowing the bin tells you
        # nothing about the outcome.
        assignments = [0] * 50 + [1] * 50
        target = ([1, 0] * 25) + ([1, 0] * 25)
        stats = compute_woe(assignments, target)
        assert stats.information_value < 0.02
        assert stats.strength == "useless"

    def test_zero_bad_bin_stays_finite(self):
        # Without smoothing this is log(x/0) and the whole table blows up.
        stats = compute_woe([0] * 30 + [1] * 30, [0] * 30 + [1] * 30)
        assert all(math.isfinite(b.woe) for b in stats.bins)

    def test_bad_rate_per_bin(self):
        stats = compute_woe([0, 0, 0, 0], [1, 1, 0, 0])
        assert stats.bins[0].bad_rate == pytest.approx(0.5)

    def test_missing_bin_is_ordered_last(self):
        assignments = [0, 1, MISSING] * 20
        target = [1, 0, 1] * 20
        stats = compute_woe(assignments, target)
        assert stats.bins[-1].label == "missing"

    def test_strength_bands(self):
        strong = compute_woe([0] * 50 + [1] * 50, [1] * 50 + [0] * 50)
        assert strong.strength == "suspicious"   # perfect separation = leakage

    def test_non_binary_target_rejected(self):
        with pytest.raises(ValueError, match="binary"):
            compute_woe([0, 1], [0, 2])

    def test_single_class_target_rejected(self):
        with pytest.raises(ValueError, match="single class"):
            compute_woe([0, 1], [1, 1])

    def test_length_mismatch_rejected(self):
        with pytest.raises(ValueError, match="targets"):
            compute_woe([0, 1], [1])

    def test_empty_sample_rejected(self):
        with pytest.raises(ValueError, match="empty"):
            compute_woe([], [])

    def test_table_formats_as_text(self):
        text = format_woe_table(compute_woe([0] * 20 + [1] * 20, [1] * 20 + [0] * 20))
        assert "WOE" in text and "IV =" in text


class TestAnalysePredictor:
    def test_end_to_end_on_a_real_relationship(self):
        values = list(range(200))
        target = [1 if v < 80 else 0 for v in values]
        stats = analyse_predictor(values, target, name="score")
        assert stats.name == "score"
        assert stats.information_value > 0.3

    def test_handles_missing_values(self):
        values = [None if i % 10 == 0 else float(i) for i in range(200)]
        target = [1 if (i or 0) < 80 else 0 for i in range(200)]
        stats = analyse_predictor(values, target, binner=Binner(strategy="equal_frequency"))
        assert any(b.label == "missing" for b in stats.bins)


class TestRankPredictors:
    def test_orders_by_information_value(self):
        n = 200
        target = [1 if i < 80 else 0 for i in range(n)]
        predictors = {
            "useless": [i % 3 for i in range(n)],
            "strong": [0 if i < 80 else 1 for i in range(n)],
        }
        ranked = rank_predictors(predictors, target, binner_factory=lambda: Binner(strategy="equal_frequency"))
        assert ranked[0].name == "strong"
        assert ranked[0].information_value > ranked[-1].information_value

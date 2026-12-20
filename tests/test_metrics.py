import pytest

from credit_risk.metrics import (
    format_lift_table,
    gini,
    kolmogorov_smirnov,
    lift_table,
    population_stability_index,
    roc_auc,
)

PERFECT_SCORES = [0.1] * 50 + [0.9] * 50
PERFECT_TARGET = [0] * 50 + [1] * 50


class TestAUC:
    def test_perfect_separation(self):
        assert roc_auc(PERFECT_SCORES, PERFECT_TARGET) == pytest.approx(1.0)

    def test_inverted_model(self):
        assert roc_auc(PERFECT_SCORES, PERFECT_TARGET[::-1]) == pytest.approx(0.0)

    def test_all_scores_tied_is_a_coin_flip(self):
        # Every applicant gets the same score: the model cannot rank at all.
        assert roc_auc([0.5] * 100, [0, 1] * 50) == pytest.approx(0.5)

    def test_known_small_case(self):
        # One bad scored above one good out of two pairings.
        assert roc_auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)

    def test_rejects_single_class(self):
        with pytest.raises(ValueError, match="single class"):
            roc_auc([0.1, 0.2], [1, 1])

    def test_rejects_non_binary_target(self):
        with pytest.raises(ValueError, match="binary"):
            roc_auc([0.1, 0.2], [0, 5])

    def test_rejects_length_mismatch(self):
        with pytest.raises(ValueError, match="targets"):
            roc_auc([0.1], [0, 1])


class TestGini:
    def test_perfect_model(self):
        assert gini(PERFECT_SCORES, PERFECT_TARGET) == pytest.approx(1.0)

    def test_random_model(self):
        assert gini([0.5] * 100, [0, 1] * 50) == pytest.approx(0.0)


class TestKS:
    def test_perfect_separation_is_one(self):
        assert kolmogorov_smirnov(PERFECT_SCORES, PERFECT_TARGET).statistic == pytest.approx(1.0)

    def test_random_model_is_near_zero(self):
        assert kolmogorov_smirnov([0.5] * 100, [0, 1] * 50).statistic == pytest.approx(0.0)

    def test_threshold_sits_between_the_populations(self):
        result = kolmogorov_smirnov(PERFECT_SCORES, PERFECT_TARGET)
        assert result.threshold == pytest.approx(0.1)

    def test_statistic_is_bounded(self):
        scores = [i / 100 for i in range(100)]
        target = [i % 2 for i in range(100)]
        assert 0.0 <= kolmogorov_smirnov(scores, target).statistic <= 1.0


class TestLiftTable:
    scores = [i / 100 for i in range(100)]
    target = [1 if i >= 80 else 0 for i in range(100)]

    def test_one_row_per_group(self):
        assert len(lift_table(self.scores, self.target, groups=10)) == 10

    def test_riskiest_decile_comes_first(self):
        rows = lift_table(self.scores, self.target, groups=10)
        assert rows[0].bad_rate >= rows[-1].bad_rate

    def test_top_deciles_capture_all_the_bads(self):
        rows = lift_table(self.scores, self.target, groups=10)
        # All 20 bads live in the top two deciles.
        assert rows[1].capture_rate == pytest.approx(1.0)

    def test_lift_above_one_in_the_worst_decile(self):
        rows = lift_table(self.scores, self.target, groups=10)
        assert rows[0].lift > 1.0

    def test_capture_rate_is_monotonic(self):
        rates = [r.capture_rate for r in lift_table(self.scores, self.target)]
        assert rates == sorted(rates)

    def test_rejects_too_few_groups(self):
        with pytest.raises(ValueError, match="2 groups"):
            lift_table(self.scores, self.target, groups=1)

    def test_formats_as_text(self):
        text = format_lift_table(lift_table(self.scores, self.target))
        assert "decile" in text and "capture" in text


class TestPSI:
    def test_identical_distributions_score_zero(self):
        sample = [i / 100 for i in range(100)]
        assert population_stability_index(sample, sample) == pytest.approx(0.0, abs=1e-6)

    def test_shifted_distribution_scores_high(self):
        expected = [i / 100 for i in range(100)]
        actual = [0.9 + i / 1000 for i in range(100)]
        assert population_stability_index(expected, actual) > 0.25

    def test_mild_shift_stays_low(self):
        expected = [i / 100 for i in range(100)]
        actual = [min(1.0, i / 100 + 0.01) for i in range(100)]
        assert population_stability_index(expected, actual) < 0.1

    def test_rejects_empty_input(self):
        with pytest.raises(ValueError, match="non-empty"):
            population_stability_index([], [1.0])

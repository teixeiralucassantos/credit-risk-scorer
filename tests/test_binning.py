import pytest

from credit_risk.binning import (
    MISSING,
    Binner,
    equal_frequency_edges,
    equal_width_edges,
    monotonic_edges,
)


class TestEqualWidth:
    def test_splits_range_evenly(self):
        assert equal_width_edges([0, 10], 2) == pytest.approx([5.0])

    def test_constant_column_yields_no_edges(self):
        assert equal_width_edges([5, 5, 5], 3) == []

    def test_empty_input(self):
        assert equal_width_edges([], 3) == []


class TestEqualFrequency:
    def test_balances_counts(self):
        edges = equal_frequency_edges(list(range(100)), 4)
        assert len(edges) == 3
        assert edges == sorted(edges)

    def test_ties_are_not_split(self):
        # Every value identical: no cut can separate equal applicants.
        assert equal_frequency_edges([7] * 50, 5) == []

    def test_heavy_tie_reduces_bin_count(self):
        edges = equal_frequency_edges([1] * 90 + [2] * 10, 10)
        assert len(edges) < 9


class TestMonotonic:
    def test_produces_monotonic_bad_rate(self):
        # Risk falls as the score rises.
        values = list(range(200))
        target = [1 if v < 100 else 0 for v in values]
        edges = monotonic_edges(values, target, max_bins=5, min_samples=20)

        groups = [[] for _ in range(len(edges) + 1)]
        for value, outcome in zip(values, target):
            placed = len(edges)
            for i, edge in enumerate(edges):
                if value < edge:
                    placed = i
                    break
            groups[placed].append(outcome)

        rates = [sum(g) / len(g) for g in groups if g]
        assert rates == sorted(rates, reverse=True)

    def test_respects_minimum_bin_size(self):
        values = list(range(100))
        target = [1 if v < 50 else 0 for v in values]
        edges = monotonic_edges(values, target, max_bins=20, min_samples=25)
        assert len(edges) + 1 <= 100 // 25

    def test_too_few_samples_yields_no_edges(self):
        assert monotonic_edges([1, 2, 3], [0, 1, 0], min_samples=20) == []


class TestBinner:
    def test_assigns_values_to_bins(self):
        binner = Binner(strategy="equal_width", bins=2).fit([0, 1, 2, 3, 4])
        assert binner.transform(0) == 0
        assert binner.transform(4) == 1

    def test_missing_becomes_its_own_category(self):
        binner = Binner(strategy="equal_width", bins=2).fit([0, 4])
        assert binner.transform(None) == MISSING
        assert binner.label_of(MISSING) == "missing"

    def test_values_beyond_training_range_fall_in_edge_bins(self):
        binner = Binner(strategy="equal_width", bins=2).fit([0, 10])
        assert binner.transform(-1000) == 0
        assert binner.transform(1000) == len(binner.bins_) - 1

    def test_transform_before_fit_raises(self):
        with pytest.raises(RuntimeError, match="fit"):
            Binner().transform(1.0)

    def test_monotonic_requires_target(self):
        with pytest.raises(ValueError, match="target"):
            Binner(strategy="monotonic").fit([1, 2, 3])

    def test_rejects_too_few_bins(self):
        with pytest.raises(ValueError, match="2 bins"):
            Binner(bins=1)

    def test_rejects_unknown_strategy(self):
        with pytest.raises(ValueError, match="strategy"):
            Binner(strategy="kmeans")

    def test_labels_are_readable(self):
        binner = Binner(strategy="equal_width", bins=2).fit([0, 10])
        assert "[-inf," in binner.label_of(0)

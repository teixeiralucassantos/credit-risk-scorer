import pytest

from credit_risk import Binner, LogisticModel, ScalingParameters, Scorecard
from credit_risk.metrics import gini


def build_sample(n: int = 400):
    """A synthetic book where risk falls as income rises."""
    income, utilisation, noise, target = [], [], [], []
    for i in range(n):
        bad = i < n // 3
        income.append(1000 + (i % 50) * 10 + (0 if bad else 2000))
        utilisation.append(0.9 - (0.0 if bad else 0.5) + (i % 7) * 0.01)
        noise.append(i % 5)
        target.append(1 if bad else 0)
    return {"income": income, "utilisation": utilisation, "noise": noise}, target


class TestLogisticModel:
    def test_learns_a_separable_problem(self):
        rows = [[-1.0] for _ in range(50)] + [[1.0] for _ in range(50)]
        target = [0] * 50 + [1] * 50
        model = LogisticModel(learning_rate=0.5, iterations=500).fit(rows, target)
        assert model.predict_proba([1.0]) > model.predict_proba([-1.0])

    def test_probabilities_are_bounded(self):
        model = LogisticModel().fit([[0.0], [1.0]], [0, 1])
        assert 0.0 <= model.predict_proba([500.0]) <= 1.0

    def test_extreme_input_does_not_overflow(self):
        # exp(1e6) would raise OverflowError without the sign-split sigmoid.
        model = LogisticModel().fit([[0.0], [1.0]], [0, 1])
        assert 0.0 <= model.predict_proba([1e6]) <= 1.0

    def test_converges_early_on_an_easy_problem(self):
        model = LogisticModel(iterations=5000, tolerance=1e-6)
        model.fit([[-1.0]] * 20 + [[1.0]] * 20, [0] * 20 + [1] * 20)
        assert model.iterations_run < 5000

    def test_predict_before_fit_raises(self):
        with pytest.raises(RuntimeError, match="fit"):
            LogisticModel().predict_proba([1.0])

    def test_ragged_rows_rejected(self):
        with pytest.raises(ValueError, match="same number"):
            LogisticModel().fit([[1.0], [1.0, 2.0]], [0, 1])

    def test_empty_matrix_rejected(self):
        with pytest.raises(ValueError, match="empty"):
            LogisticModel().fit([], [])

    def test_invalid_learning_rate_rejected(self):
        with pytest.raises(ValueError, match="learning_rate"):
            LogisticModel(learning_rate=0)


class TestScaling:
    def test_standard_card_anchors_at_base_points(self):
        import math

        scaling = ScalingParameters(base_points=600, base_odds=50, pdo=20)
        points = scaling.offset + scaling.factor * math.log(50)
        assert points == pytest.approx(600.0)

    def test_doubling_odds_adds_pdo_points(self):
        import math

        scaling = ScalingParameters(base_points=600, base_odds=50, pdo=20)
        at_50 = scaling.offset + scaling.factor * math.log(50)
        at_100 = scaling.offset + scaling.factor * math.log(100)
        assert at_100 - at_50 == pytest.approx(20.0)


@pytest.fixture
def fitted_card():
    data, target = build_sample()
    card = Scorecard(["income", "utilisation", "noise"])
    card.fit(data, target, binner_factory=lambda: Binner(strategy="equal_frequency", bins=5))
    return card, data, target


class TestScorecard:
    def test_selects_the_informative_predictors(self, fitted_card):
        card, _, _ = fitted_card
        assert "income" in card.selected_
        assert "utilisation" in card.selected_

    def test_drops_the_noise_predictor(self, fitted_card):
        card, _, _ = fitted_card
        assert card.statistics_["noise"].information_value < 0.02
        assert "noise" not in card.selected_

    def test_scores_sit_in_a_plausible_range(self, fitted_card):
        card, data, _ = fitted_card
        record = {name: data[name][0] for name in data}
        assert 200 <= card.score(record) <= 1000

    def test_lower_risk_applicant_scores_higher(self, fitted_card):
        card, data, target = fitted_card
        bad_index = target.index(1)
        good_index = target.index(0)
        bad = {name: data[name][bad_index] for name in data}
        good = {name: data[name][good_index] for name in data}
        assert card.score(good) > card.score(bad)

    def test_probability_is_higher_for_the_risky_applicant(self, fitted_card):
        card, data, target = fitted_card
        bad = {name: data[name][target.index(1)] for name in data}
        good = {name: data[name][target.index(0)] for name in data}
        assert card.probability(bad) > card.probability(good)

    def test_model_discriminates_on_its_training_book(self, fitted_card):
        card, data, target = fitted_card
        probabilities = [
            card.probability({name: data[name][i] for name in data})
            for i in range(len(target))
        ]
        assert gini(probabilities, target) > 0.8

    def test_report_mentions_selection_outcome(self, fitted_card):
        card, _, _ = fitted_card
        report = card.report()
        assert "selected" in report and "dropped" in report

    def test_export_contains_weights(self, fitted_card):
        card, _, _ = fitted_card
        payload = card.to_dict()
        assert len(payload["weights"]) == len(card.selected_)
        assert "intercept" in payload

    def test_saves_a_report_file(self, fitted_card, tmp_path):
        card, _, _ = fitted_card
        path = tmp_path / "card.txt"
        card.save_report(path)
        assert "IV =" in path.read_text(encoding="utf-8")

    def test_scoring_before_fit_raises(self):
        with pytest.raises(RuntimeError, match="fit"):
            Scorecard(["x"]).score({"x": 1})

    def test_missing_column_rejected(self):
        with pytest.raises(KeyError, match="absent"):
            Scorecard(["absent_column"]).fit({"other": [1, 2]}, [0, 1])

    def test_empty_predictor_list_rejected(self):
        with pytest.raises(ValueError, match="at least one predictor"):
            Scorecard([])

    def test_all_predictors_weak_raises_instead_of_fitting_noise(self):
        data = {"noise": [i % 3 for i in range(90)]}
        target = [i % 2 for i in range(90)]
        with pytest.raises(ValueError, match="no predictor reached"):
            Scorecard(["noise"]).fit(
                data, target, binner_factory=lambda: Binner(strategy="equal_frequency", bins=3)
            )

    def test_unseen_applicant_with_missing_field_still_scores(self, fitted_card):
        card, _, _ = fitted_card
        assert isinstance(card.score({"income": None, "utilisation": None}), int)

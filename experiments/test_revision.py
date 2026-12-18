"""Correctness and information-order tests for the review experiments."""

import unittest

import numpy as np
from scipy.special import expit

from .algorithms import DefensiveBooster, OnlineGradientBoosting
from .revision_baselines import (
    AdaptiveSquaredRegressor, BatchedLinearOGB, LogisticAdaGrad, RecursiveRidge,
    ScaledFiniteOracle,
)
from .revision_stumps import StumpDictionary
from .report_revision import simple_temporal_controls
from .run_revision import (
    RevisionData, candidate_specifications, reliability_bins, root_diagnostics,
    run_predictions, select_candidates,
)
from .weak_learners import LinearSecondOrderOracle
from .weak_learners import FiniteSecondOrderLinearOracle


class RevisionBaselinesTest(unittest.TestCase):
    def test_ridge_and_vaw_match_direct_matrix_solves(self):
        rng = np.random.default_rng(723)
        X = rng.normal(size=(100, 8))
        y = rng.uniform(-1, 1, len(X))
        for regularization in (0.001, 0.1, 10):
            for forward in (False, True):
                model = RecursiveRidge(8, regularization, forward)
                A = regularization * np.eye(8)
                b = np.zeros(8)
                for x, label in zip(X, y):
                    matrix = A + np.outer(x, x) if forward else A
                    expected = np.clip(x @ np.linalg.solve(matrix, b), -1, 1)
                    self.assertAlmostEqual(model.step(x, label)["score"], expected, places=9)
                    A += np.outer(x, x)
                    b += label * x
                    np.testing.assert_allclose(model.weights, np.linalg.solve(A, b), atol=2e-9)

    def test_ogb_vectorization_matches_reference_states(self):
        rng = np.random.default_rng(11)
        X = rng.normal(size=(180, 9))
        X /= np.linalg.norm(X, axis=1)[:, None]
        y = rng.uniform(-1, 1, len(X))
        for count in (1, 5, 20):
            for eta in (1.0 / count, 1.0):
                reference = OnlineGradientBoosting(
                    lambda: LinearSecondOrderOracle(9), count, eta)
                batch = BatchedLinearOGB(9, count, eta)
                for x, label in zip(X, y):
                    a, b = reference.step(x, label), batch.step(x, label)
                    self.assertAlmostEqual(a["score"], b["score"], places=12)
                    np.testing.assert_allclose(batch.sigma, reference.sigma, atol=1e-12)
                    np.testing.assert_allclose(batch.weights, [v.w for v in reference.learners], atol=1e-12)
                    np.testing.assert_allclose(batch.variance, [v.variance for v in reference.learners], atol=1e-12)

    def test_ogb_nondefault_oracle_rate_matches_reference(self):
        rng = np.random.default_rng(12)
        for rate in (0.25, 4.0, 16.0):
            reference = OnlineGradientBoosting(
                lambda: LinearSecondOrderOracle(3, eta_scale=0.5 * rate), 5, 0.7)
            batch = BatchedLinearOGB(3, 5, 0.7, oracle_rate=rate)
            for _ in range(100):
                x = rng.normal(size=3)
                x /= np.linalg.norm(x)
                y = rng.uniform(-1, 1)
                self.assertAlmostEqual(reference.step(x, y)["score"], batch.step(x, y)["score"], places=11)

    def test_default_scaled_finite_oracle_is_identical(self):
        reference, scaled = FiniteSecondOrderLinearOracle(3), ScaledFiniteOracle(3)
        rng = np.random.default_rng(21)
        for _ in range(100):
            x = rng.uniform(-1, 1, 3)
            self.assertEqual(reference.predict(x), scaled.predict(x))
            gain = rng.uniform(-2, 2)
            reference.update_gain(x, gain)
            scaled.update_gain(x, gain)

    def test_prediction_precedes_current_label(self):
        factories = [lambda: RecursiveRidge(2), lambda: RecursiveRidge(2, forward=True),
                     lambda: LogisticAdaGrad(2), lambda: AdaptiveSquaredRegressor(2, 10),
                     lambda: BatchedLinearOGB(2, 5, 0.4)]
        for factory in factories:
            left, right = factory(), factory()
            for x, y in ((np.array([1., 0.]), 1), (np.array([0., 1.]), -1)):
                left.step(x, y)
                right.step(x, y)
            x = np.array([0.5, 0.5])
            self.assertEqual(left.step(x, -1)["score"], right.step(x, 1)["score"])

    def test_logistic_update_and_regularization(self):
        model = LogisticAdaGrad(2, 0.3, 0.01)
        model.weights[:] = [1., -2.]
        x = np.array([0.6, 0.8])
        old = model.weights.copy()
        p = expit(old @ x)
        gradient = (p - 1) * x + 0.01 * old
        result = model.step(x, 1)
        self.assertAlmostEqual(result["score"], 2 * p - 1)
        np.testing.assert_allclose(model.weights,
                                  old - 0.3 * gradient / (np.abs(gradient) + 1e-8))

    def test_squared_regressor_uses_unclipped_gradient(self):
        model = AdaptiveSquaredRegressor(1, radius=10)
        model.weights[:] = 3
        self.assertEqual(model.step(np.ones(1), 1)["score"], 1)
        self.assertLess(model.weights[0], 3)


class RevisionProtocolTest(unittest.TestCase):
    def test_selection_ignores_test_performance(self):
        rows = [
            {"id": "a", "specification": {"family": "ridge"},
             "validation": {"mse": 0.1}, "evaluation": {"mse": 0.9}},
            {"id": "b", "specification": {"family": "ridge"},
             "validation": {"mse": 0.2}, "evaluation": {"mse": 0.0}},
        ]
        self.assertEqual(select_candidates(rows)[0]["id"], "a")

    def test_ogb_grid_respects_original_parameter_domain(self):
        specs = candidate_specifications(["ogb"], [1, 5, 20, 100], True)
        for spec in specs:
            self.assertLessEqual(1 / spec["N"], spec["eta"])
            self.assertLessEqual(spec["eta"], 1)
        self.assertEqual(len({tuple(sorted(s.items())) for s in specs}), len(specs))

    def test_shared_oracle_rate_grid(self):
        specs = candidate_specifications(["defensive", "unboosted", "ogb"], [5], True,
                                          oracle_rates=(0.25, 1.0, 4.0))
        for family in ("defensive", "unboosted", "ogb"):
            self.assertEqual({s["oracle_rate"] for s in specs if s["family"] == family}, {0.25, 1., 4.})

    def test_stumps_are_fixed_after_initialization(self):
        prefix = np.arange(20.).reshape(10, 2)
        dictionary = StumpDictionary.fit(prefix, ["a", "b"], 3)
        before = dictionary.thresholds.copy()
        output = dictionary.transform(np.array([[1e6, -1e6], [np.nan, np.nan]]))
        np.testing.assert_array_equal(before, dictionary.thresholds)
        self.assertEqual(output.shape, (2, 7))
        self.assertTrue(np.all(np.abs(output) == 1))
        self.assertTrue(np.all(output[:, 0] == 1))

    def test_reliability_counts_include_endpoints(self):
        rows = reliability_bins(np.array([-1., 0., 1.]), np.array([-1., 1., 1.]))
        self.assertEqual(sum(row["count"] for row in rows), 3)
        self.assertEqual(rows[0]["count"], 1)
        self.assertEqual(rows[-1]["count"], 1)

    def test_root_diagnostic_replay(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(100, 3))
        X /= np.linalg.norm(X, axis=1)[:, None]
        y = rng.choice([-1., 1.], len(X))
        data = RevisionData("toy", X, y, True, "linear", 10, 20, {})
        model = DefensiveBooster(lambda: LinearSecondOrderOracle(3))
        scores, _, _, h, weights = run_predictions(model, data, len(y), 20, True)
        diagnostic = root_diagnostics(scores, y, h, weights, 20)
        self.assertEqual(diagnostic["rounds"], 80)
        self.assertAlmostEqual(diagnostic["interior_fraction"] + diagnostic["boundary_fraction"], 1.)

    def test_temporal_controls_use_only_previous_outcomes(self):
        result = simple_temporal_controls(np.array([-1., 1., 1., -1.]), 1, True)
        self.assertAlmostEqual(result["Previous outcome"]["mse"], 2 / 3)
        self.assertAlmostEqual(result["Mean of past outcomes"]["mse"],
                               (1 + 0.25 + (2 / 3) ** 2) / 3)


if __name__ == "__main__":
    unittest.main()

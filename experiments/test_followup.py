"""Reference, chronology, and construction tests for adaptation comparisons."""

import copy
import unittest

import numpy as np

from .adaptive_mechanisms import DyadicSquaredRegressor, RestartedDirect, mixed_data, interval_diagnostic
from .revision_baselines import AdaptiveSquaredRegressor
from .run_followup import build, specifications
from .weak_learners import DyadicAdaptMLProd
from .dyadic_logistic import DyadicLogisticRegressor
from .revision_baselines import LogisticAdaGrad


class FollowupTests(unittest.TestCase):
    def test_dyadic_logistic_matches_independent_copies(self):
        rng = np.random.default_rng(7)
        a = DyadicLogisticRegressor(5, 300, .3)
        meta = DyadicAdaptMLProd(300)
        learners = [None]*meta.num_active_specialists
        for _ in range(300):
            x, y = rng.uniform(-1., 1., 5), int(rng.choice([-1, 1]))
            for i, reset in enumerate(meta.start_round()):
                if reset:
                    learners[i] = LogisticAdaGrad(5, .3)
            predictions = np.array([model.step(x, y)["score"] for model in learners])
            score = meta.aggregate(predictions)
            meta.update(y-score)
            self.assertAlmostEqual(score, a.step(x, y)["score"], places=12)
            np.testing.assert_allclose(a.weights, [m.weights for m in learners], atol=1e-11)

    def test_dyadic_squared_matches_independent_copies(self):
        rng = np.random.default_rng(9)
        for radius in [1., 3.]:
            a = DyadicSquaredRegressor(5, 300, radius)
            meta = DyadicAdaptMLProd(300)
            learners = [None]*meta.num_active_specialists
            for _ in range(300):
                x, y = rng.uniform(-1., 1., 5), int(rng.choice([-1, 1]))
                for i, reset in enumerate(meta.start_round()):
                    if reset:
                        learners[i] = AdaptiveSquaredRegressor(5, radius)
                predictions = np.array([model.step(x, y)["score"] for model in learners])
                score = meta.aggregate(predictions)
                meta.update(y-score)
                self.assertAlmostEqual(score, a.step(x, y)["score"], places=12)
                np.testing.assert_allclose(a.weights, [m.weights for m in learners], atol=1e-11)
                np.testing.assert_allclose(a.variance, [m.variance for m in learners], atol=1e-9)

    def test_no_label_leakage(self):
        rng = np.random.default_rng(2)
        for spec in specifications("mixed"):
            model = build(spec, 4, 100)
            for _ in range(15):
                model.step(rng.choice([-1., 1.], 4), int(rng.choice([-1, 1])))
            other = copy.deepcopy(model)
            x = rng.choice([-1., 1.], 4)
            self.assertEqual(model.step(x, 1)["score"], other.step(x, -1)["score"])

    def test_construction_and_local_identity(self):
        X, y, truth, meta = mixed_data(18000, 12)
        X2, y2, _, meta2 = mixed_data(18000, 12)
        np.testing.assert_array_equal(X, X2)
        np.testing.assert_array_equal(y, y2)
        self.assertEqual(meta, meta2)
        self.assertEqual(meta["validation_end"], meta["phases"][3]["start"])
        for phase in meta["phases"]:
            lo, hi = phase["start"], phase["end"]
            if phase["regime"] == "majority":
                np.testing.assert_array_equal(y[lo:hi], 2*truth[lo:hi]-1)
            elif phase["regime"] == "coins":
                np.testing.assert_array_equal(truth[lo:hi], .5)
            else:
                self.assertGreaterEqual(truth[lo:hi].min(), .2-1e-12)
                self.assertLessEqual(truth[lo:hi].max(), .8+1e-12)
        scores = np.zeros(len(y))
        d = interval_diagnostic(X, y, scores, truth, 0, 1000)
        self.assertAlmostEqual(d["edge"], np.max(abs(X[:1000].T @ y[:1000]))/1000)
        self.assertEqual(d["density"], .5)
        d = interval_diagnostic(X, y, y.astype(float), truth, 0, 1000)
        self.assertIsNone(d["edge"])

    def test_restarts(self):
        a = RestartedDirect(2, "squared", 1., 10)
        for _ in range(10):
            a.step(np.ones(2), 1)
        self.assertEqual(a.step(np.ones(2), -1)["score"], 0.)


if __name__ == "__main__":
    unittest.main()

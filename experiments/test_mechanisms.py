"""Checks for finite-class mechanism experiments."""

import copy
import unittest

import numpy as np

from .algorithms import OnlineGradientBoosting
from .mechanism_algorithms import BatchedFiniteOGB, MultiaccuracyOnly, state_bytes
from .run_mechanisms import finite_data, diagnostics, build, specifications
from .weak_learners import FiniteSecondOrderLinearOracle


class MechanismTests(unittest.TestCase):
    def test_batched_ogb(self):
        rng = np.random.default_rng(2)
        for count in [1, 5, 20]:
            a = BatchedFiniteOGB(7, count, .3)
            b = OnlineGradientBoosting(lambda: FiniteSecondOrderLinearOracle(7), count, .3)
            for _ in range(250):
                x, y = rng.uniform(-1, 1, 7), int(rng.choice([-1, 1]))
                self.assertAlmostEqual(a.step(x, y)["score"], b.step(x, y)["score"], places=12)
                np.testing.assert_allclose(a.gains, np.array([h.cumulative_gains for h in b.learners]), atol=1e-10)
                np.testing.assert_allclose(a.variance, [h.variance for h in b.learners], atol=1e-10)
                np.testing.assert_allclose(a.sigma, b.sigma, atol=1e-10)

    def test_ablation_inequality(self):
        model = MultiaccuracyOnly(5)
        rng = np.random.default_rng(4)
        for _ in range(300):
            x, y = rng.choice([-1., 1.], 5), int(rng.choice([-1, 1]))
            out = model.step(x, y)
            self.assertLessEqual(out["extra"]["h_hat"]*(y-out["score"]), 1e-12)
            self.assertIn(out["score"], [-1., 1.])

    def test_no_current_label_leakage(self):
        rng = np.random.default_rng(6)
        for spec in specifications([2]):
            model = build(spec, 4)
            for _ in range(10):
                model.step(rng.choice([-1., 1.], 4), int(rng.choice([-1, 1])))
            clone = copy.deepcopy(model)
            x = rng.choice([-1., 1.], 4)
            self.assertEqual(model.step(x, 1)["score"], clone.step(x, -1)["score"])

    def test_data_and_dictionary(self):
        for name in ["majority", "probabilities", "coins", "binary_aggregation"]:
            X, y, truth, planted, meta = finite_data(name, 2000, 10)
            X2, y2, _, _, _ = finite_data(name, 2000, 10)
            np.testing.assert_array_equal(X, X2)
            np.testing.assert_array_equal(y, y2)
            self.assertLessEqual(np.max(abs(X)), 1)
            if name != "binary_aggregation":
                for h in planted.T:
                    self.assertTrue(any(np.array_equal(h, col) or np.array_equal(h, -col) for col in X.T))
            if name == "majority":
                self.assertGreaterEqual(np.min(y*planted.mean(axis=1)), 1/3-1e-12)
            if name == "probabilities":
                np.testing.assert_allclose(truth, .5+.1*planted.sum(axis=1))

    def test_certificates(self):
        X, y, _, planted, _ = finite_data("majority", 1000, 1)
        model = build(dict(family="defensive"), X.shape[1])
        results = [model.step(x, int(v)) for x, v in zip(X, y)]
        scores = np.array([v["score"] for v in results])
        h = np.array([v["extra"]["h_hat"] for v in results])
        d = diagnostics(X, y, scores, h, planted)
        r, w = y-scores, abs(y-scores)/2
        np.testing.assert_allclose(w*y, r/2)
        self.assertAlmostEqual(d["edge"][-1], np.max(abs(X.T @ r))/(2*w.sum()))
        self.assertTrue(np.all(np.array(d["oracle_gain"]) <= np.array(d["scalar_gain_envelope"])+1e-9))
        self.assertTrue(np.all(np.array(d["oracle_regret"]) >= np.array(d["margin_regret_lower_bound"])-1e-9))

    def test_memory_deduplicates(self):
        array = np.ones(10000)
        self.assertLess(state_bytes([array, array])-state_bytes([array]), 100)
        self.assertGreater(state_bytes(array), array.nbytes)


if __name__ == "__main__":
    unittest.main()

"""Check the specialization against independent scalar weak learners."""

import unittest

import numpy as np

from .batched_classifiers import BatchedFiniteClassifierBoost
from .run_mechanisms import build


class BatchedClassifiersTest(unittest.TestCase):
    def test_rounds_scores_and_weights(self):
        rng = np.random.default_rng(37)
        for n, dim in [(1, 3), (7, 9), (20, 61), (100, 61)]:
            X = rng.integers(-1, 2, (130, dim)).astype(float)
            X[::5] = X[0]
            labels = rng.choice([-1, 1], len(X))
            for family in ("osboost", "bbm", "adaboost_ol"):
                with self.subTest(stages=n, family=family):
                    spec = dict(family=family, N=n, gamma=.2)
                    scalar, batched = build(spec, dim), BatchedFiniteClassifierBoost(spec, dim)
                    for x, y in zip(X, labels):
                        a, b = scalar.step(x, int(y)), batched.step(x, int(y))
                        self.assertEqual(a["score"], b["score"])
                        for key, value in a["extra"].items():
                            self.assertAlmostEqual(value, b["extra"][key], places=13)
                        np.testing.assert_array_equal([s.logw for s in scalar.learners], batched.logw)
                        for key in ("alpha", "log_expert_weights"):
                            if hasattr(scalar, key):
                                np.testing.assert_array_equal(getattr(scalar, key), getattr(batched, key))

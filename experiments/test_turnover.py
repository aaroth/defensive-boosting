"""Independent-copy and observation-order checks for the final controls."""

import copy
import math
import unittest

import numpy as np

from .algorithms import OnlineGradientBoosting
from .run_followup import build as build_original
from .turnover_algorithms import DiagnosticDyadic, DyadicFiniteOGB, build
from .weak_learners import FiniteSecondOrderLinearOracle


class TurnoverTests(unittest.TestCase):
    def test_ensemble_matches_independent_original_algorithms(self):
        rng = np.random.default_rng(71)
        for offset in [0, 13]:
            for count in [1, 5]:
                eta = 1. if count == 1 else math.log(count)/count
                model = DyadicFiniteOGB(4, 150, count, eta, offset, True)
                meta = DiagnosticDyadic(150, offset)
                copies = [None]*meta.num_active_specialists
                for _ in range(150):
                    x, y = rng.uniform(-1, 1, 4), int(rng.choice([-1, 1]))
                    for i, reset in enumerate(meta.start_round()):
                        if reset:
                            copies[i] = OnlineGradientBoosting(
                                lambda: FiniteSecondOrderLinearOracle(4), count, eta)
                    predictions = np.array([m.step(x, y)["score"] for m in copies])
                    expected = meta.aggregate(predictions)
                    meta.update(y-expected)
                    actual = model.step(x, y)["score"]
                    self.assertAlmostEqual(expected, actual, places=12)
                    np.testing.assert_allclose(model.sigma, [m.sigma for m in copies], atol=1e-12)
                    np.testing.assert_array_equal(model.ages, [m.t for m in copies])

    def test_zero_offset_replays_original_controls(self):
        rng = np.random.default_rng(21)
        for spec in [dict(family="adaptive_defensive"),
                     dict(family="dyadic_logistic", parameter=.3),
                     dict(family="dyadic_squared", parameter=3.)]:
            original, instrumented = build_original(spec, 5, 150), build(spec, 5, 150, True)
            for _ in range(150):
                x, y = rng.uniform(-1, 1, 5), int(rng.choice([-1, 1]))
                self.assertEqual(original.step(x, y)["score"], instrumented.step(x, y)["score"])

    def test_shifted_calendar(self):
        for horizon in [18000, 30000]:
            zero, shifted = DiagnosticDyadic(horizon), DiagnosticDyadic(horizon, 1024)
            self.assertEqual(zero.num_active_specialists, shifted.num_active_specialists)
        meta = DiagnosticDyadic(20, 3)
        for t in range(1, 21):
            mask = meta.start_round()
            expected = np.ones_like(mask) if t == 1 else ((t-1+3) % meta.lengths == 0)
            np.testing.assert_array_equal(mask, expected)
            meta.aggregate(np.zeros_like(meta.lengths, dtype=float))
            meta.update(0.)

    def test_current_label_does_not_affect_forecast(self):
        rng = np.random.default_rng(9)
        specs = [dict(family="adaptive_defensive", offset=13),
                 dict(family="dyadic_logistic", parameter=.3, offset=13),
                 dict(family="dyadic_squared", parameter=3., offset=13),
                 dict(family="dyadic_ogb", N=5, eta=.3, offset=13)]
        for spec in specs:
            model = build(spec, 4, 200, True)
            for _ in range(40):
                model.step(rng.uniform(-1, 1, 4), int(rng.choice([-1, 1])))
            other = copy.deepcopy(model)
            x = rng.uniform(-1, 1, 4)
            self.assertEqual(model.step(x, 1)["score"], other.step(x, -1)["score"])


if __name__ == "__main__":
    unittest.main()

"""Matched-readout and restart correctness checks."""

import copy
import unittest

import numpy as np

from .algorithms import DefensiveBooster
from .matched_trees import MatchedTree, drift_data
from .tree_oracles import TreeOracle


class MatchedTests(unittest.TestCase):
    def test_matches_original(self):
        X, y, _ = drift_data("stationary", 1000, 3)
        for signal in ["hard", "soft"]:
            a = MatchedTree(signal=signal)
            b = DefensiveBooster(lambda: TreeOracle(depth=4, grace=50, output=signal))
            for x, label in zip(X, y):
                self.assertAlmostEqual(a.step(x, label)["score"], b.step(x, label)["score"], places=14)

    def test_own_residual_and_matched_input(self):
        class Recorder:
            def predict(self, x):
                return .25
            def update_gain(self, x, c):
                self.c = c
        for training in ["ordinary", "residual"]:
            for readout in ["logistic", "defensive"]:
                a = MatchedTree(training=training, readout=readout, signal="soft")
                a.weak = Recorder()
                out = a.step({}, -1)
                self.assertEqual(out["extra"]["h_hat"], .25)
                self.assertEqual(a.weak.c, -1-out["score"] if training == "residual" else -1)

    def test_prediction_before_label_and_restart(self):
        X, y, _ = drift_data("stationary", 150, 3)
        for readout in ["defensive", "logistic"]:
            a = MatchedTree(readout=readout, restart=100)
            for x, label in zip(X[:100], y[:100]):
                a.step(x, label)
            b = copy.deepcopy(a)
            fresh = MatchedTree(readout=readout)
            score = a.step(X[100], 1)["score"]
            self.assertEqual(score, b.step(X[100], -1)["score"])
            self.assertEqual(score, fresh.step(X[100], 1)["score"])


if __name__ == "__main__":
    unittest.main()

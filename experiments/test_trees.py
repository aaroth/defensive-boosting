"""Checks for the heuristic tree experiments and chronological protocol."""

import copy
import importlib.util
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

if importlib.util.find_spec("river") is None:
    raise unittest.SkipTest("optional tree suite requires experiments/requirements-trees.txt")

from .algorithms import DefensiveBooster, OnlineGradientBoosting, OnlineBBM, AdaBoostOL, OnlineSmoothBoost
from .tree_oracles import TreeOracle, DirectTree, tree_statistics
from .tree_streams import linear_encoding, load_tree_data, synthetic_frame
from .run_trees import specifications, group, build


class TreeTests(unittest.TestCase):
    def test_weighted_identity(self):
        for c in [-2., -.2, 0., .3, 2.]:
            for h in [-1., 1.]:
                weighted_error = abs(c) * (h != (1 if c >= 0 else -1))
                self.assertAlmostEqual(weighted_error, (abs(c)-c*h)/2)

    def test_update_exact_weights_and_labels(self):
        class Recorder:
            def __init__(self):
                self.updates = []
            def learn_one(self, x, y, w):
                self.updates.append((x, y, w))
        oracle = TreeOracle()
        oracle.model = Recorder()
        x = {"x": 2.}
        for c in [-.25, 0., 1.5]:
            oracle.update_gain(x, c)
        self.assertEqual(oracle.model.updates, [(x, -1, .25), (x, 1, 1.5)])

    def test_predict_before_label(self):
        factory = lambda: TreeOracle(depth=2, grace=10)
        algorithms = [DefensiveBooster(factory), DirectTree(factory()), DirectTree(factory(), .1),
                      OnlineGradientBoosting(factory, 3), OnlineBBM(factory, 3),
                      AdaBoostOL(factory, 3), OnlineSmoothBoost(factory, 3)]
        rng = np.random.default_rng(9)
        for algorithm in algorithms:
            for _ in range(100):
                x = {"x": float(rng.normal())}
                algorithm.step(x, 1 if x["x"] > 0 else -1)
            clone = copy.deepcopy(algorithm)
            self.assertEqual(algorithm.step({"x": .4}, 1)["score"],
                             clone.step({"x": .4}, -1)["score"])

    def test_depth_and_weighted_majority(self):
        for kind in ["ht", "efdt", "hat"]:
            oracle = TreeOracle(depth=2, grace=10, kind=kind)
            oracle.update_weighted({"x": 0.}, 1, .25)
            oracle.update_weighted({"x": 0.}, -1, .75)
            self.assertAlmostEqual(oracle.probability({"x": 0.}), .25)
            self.assertEqual(oracle.predict({"x": 0.}), -1)
            self.assertEqual(tree_statistics(DirectTree(oracle))["copies"], 1)

    def test_prefix_encoding(self):
        frame = pd.DataFrame({"numeric": [0., 1., 100.], "cat": ["a", "b", "new"]})
        a, meta_a = linear_encoding(frame, 2)
        changed = frame.copy()
        changed.loc[2] = [-1000., "another"]
        b, meta_b = linear_encoding(changed, 2)
        self.assertEqual(meta_a, meta_b)
        np.testing.assert_array_equal(a[:2], b[:2])
        self.assertEqual(a[-1, -1], 1.)

    def test_majority_edge(self):
        frame, y, q, metadata = synthetic_frame("tree_majority", 2000, 0)
        X = frame.to_numpy()
        h = np.column_stack([np.where(X[:, 2*j+1] >= np.where(X[:, 2*j] >= 0, .25, -.25), 1, -1)
                             for j in range(3)])
        self.assertGreaterEqual(np.min(y * h.mean(axis=1)), 1/3 - 1e-10)
        self.assertTrue(np.all(np.mean(y[:, None] != h, axis=0) > .1))
        np.testing.assert_array_equal(y, 2*q-1)
        self.assertEqual(metadata["smooth_edge"], 1/3)

    def test_reproducibility(self):
        a = load_tree_data("tree_noisy", seed=5, rounds=1000)
        b = load_tree_data("tree_noisy", seed=5, rounds=1000)
        self.assertEqual(a.metadata, b.metadata)
        np.testing.assert_array_equal(a.y, b.y)

    def test_adaptive_leaf(self):
        oracle = TreeOracle(output="adaptive", grace=10000)
        x = {"x": 0.}
        self.assertEqual(oracle.predict(x), 0.)
        oracle.update_gain(x, 1.)
        oracle.update_gain(x, -.25)
        self.assertAlmostEqual(oracle.predict(x), np.tanh(.75/np.sqrt(3.5)))
        with self.assertRaises(ValueError):
            TreeOracle(kind="hat", output="adaptive")

    def test_adaptive_leaf_after_split(self):
        oracle = TreeOracle(output="adaptive", grace=10, delta=.1)
        rng = np.random.default_rng(13)
        for _ in range(1000):
            x = {"x": float(rng.uniform(-1, 1))}
            self.assertLessEqual(abs(oracle.predict(x)), 1.)
            oracle.update_gain(x, 1. if x["x"] >= 0 else -1.)
        self.assertGreater(oracle.model.summary["n_nodes"], 1)
        self.assertGreater(oracle.predict({"x": .8}), .8)
        self.assertLess(oracle.predict({"x": -.8}), -.8)

    def test_band_majority_edge(self):
        frame, y, _, _ = synthetic_frame("bands_majority", 2000, 6)
        h = np.where(np.abs(frame.to_numpy()[:, :3]) < .5, 1, -1)
        self.assertGreaterEqual(np.min(y * h.mean(axis=1)), 1/3-1e-10)

    def test_candidate_factories(self):
        args = SimpleNamespace(kind="ht", depths=[2], graces=[50], counts=[1, 5],
                               families=["defensive_hard", "defensive_soft", "tree", "calibrated_tree",
                                         "ogb_hard", "ogb_soft", "bbm", "adaboost_ol", "osboost"])
        for spec in specifications(args):
            result = build(spec, 3, 0).step({"x": .1}, 1)
            self.assertLessEqual(abs(result["score"]), 1.)
            self.assertIn(spec["family"], group(spec))


if __name__ == "__main__":
    unittest.main()

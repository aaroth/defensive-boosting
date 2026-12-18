"""Heuristic weighted-tree interfaces; no adversarial regret is claimed.

For binary h, |c| 1{h != sign(c)} = (|c| - c h)/2. Thus the
linear-gain update is a weighted classification example, not residual
regression. Probability-valued leaves are an additional heuristic variant.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from river import tree

from .algorithms import _round_result
from .revision_baselines import LogisticAdaGrad


@dataclass
class TreeOracle:
    depth: int = 3
    grace: int = 50
    kind: str = "ht"
    output: str = "hard"
    delta: float = 1e-5
    weight_scale: float = 1.0
    gain_rate: float = 1.0
    seed: int = 0

    def __post_init__(self):
        if self.depth < 1 or self.grace < 1 or self.weight_scale <= 0:
            raise ValueError("invalid tree parameters")
        if self.output not in {"hard", "soft", "adaptive"}:
            raise ValueError("output must be hard, soft, or adaptive")
        if self.kind == "hat" and self.output == "adaptive":
            raise ValueError("adaptive leaf scoring is only defined for HT/EFDT, not HAT alternate trees")
        parameters = dict(max_depth=self.depth, grace_period=self.grace,
                          leaf_prediction="mc", binary_split=True, delta=self.delta,
                          tau=0.05, max_size=32.0, memory_estimate_period=100000)
        if self.kind == "ht":
            self.model = tree.HoeffdingTreeClassifier(**parameters)
        elif self.kind == "efdt":
            self.model = tree.ExtremelyFastDecisionTreeClassifier(
                **parameters, min_samples_reevaluate=self.grace)
        elif self.kind == "hat":
            self.model = tree.HoeffdingAdaptiveTreeClassifier(
                **parameters, bootstrap_sampling=False, seed=self.seed)
        else:
            raise ValueError(f"unknown tree kind {self.kind}")

    def probability(self, x: dict) -> float:
        probabilities = self.model.predict_proba_one(x)
        return float(probabilities.get(1, 0.0)) if probabilities else 0.5

    def predict(self, x: dict) -> float:
        if self.output == "adaptive":
            # Smooth the weighted majority by its accumulated evidence, rather
            # than treating weighted class frequencies as forecast probabilities.
            # Splits inherit approximate statistics, so this remains heuristic.
            root = self.model._root
            if root is None:
                return 0.0
            leaf = root.traverse(x, until_leaf=True) if hasattr(root, "traverse") else root
            positive, negative = leaf.stats.get(1, 0.0), leaf.stats.get(-1, 0.0)
            evidence = (positive-negative) / math.sqrt(1.0 + 2.0*(positive+negative))
            return math.tanh(self.gain_rate * evidence)
        probability = self.probability(x)
        if self.output == "soft":
            return 2 * probability - 1
        return 1.0 if probability >= 0.5 else -1.0

    def update_gain(self, x: dict, coefficient: float) -> None:
        if not math.isfinite(coefficient):
            raise ValueError("nonfinite linear coefficient")
        if coefficient != 0:
            self.update_weighted(x, 1 if coefficient > 0 else -1, abs(coefficient))

    def update_weighted(self, x: dict, y: float, weight: float) -> None:
        if y not in (-1, 1) or weight < 0 or not math.isfinite(weight):
            raise ValueError("weighted classification requires binary y and finite w >= 0")
        if weight:
            self.model.learn_one(x, int(y), w=self.weight_scale * weight)


class DirectTree:
    """Native tree probabilities, optionally calibrated before seeing each label."""

    def __init__(self, oracle: TreeOracle, calibration_rate: float | None = None):
        self.weak = oracle
        self.calibrator = (LogisticAdaGrad(2, calibration_rate)
                           if calibration_rate is not None else None)

    def step(self, x: dict, y: float) -> dict:
        probability = self.weak.probability(x)
        score = 2 * probability - 1
        if self.calibrator is not None:
            # Use the pre-update tree score, not its fitted value after y is seen.
            result = self.calibrator.step(np.array([1.0, score]), y)
        else:
            result = _round_result("tree", score, y)
        self.weak.update_weighted(x, y, 1.0)
        return result


def tree_statistics(algorithm) -> dict:
    learners = getattr(algorithm, "learners", None)
    if learners is None:
        weak = getattr(algorithm, "weak", getattr(algorithm, "learner", None))
        learners = [] if weak is None else [weak]
    summaries = [learner.model.summary for learner in learners if isinstance(learner, TreeOracle)]
    return {"copies": len(summaries),
            "nodes": sum(summary["n_nodes"] or 0 for summary in summaries),
            "max_height": max((summary["height"] for summary in summaries), default=0),
            "observed_weight": sum(summary["total_observed_weight"] for summary in summaries)}

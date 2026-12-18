"""Cross tree-training signals with matched scalar readouts, including restarts."""

import numpy as np

from .algorithms import DefensiveBooster, _round_result
from .revision_baselines import LogisticAdaGrad
from .tree_oracles import TreeOracle
from .weak_learners import ScalarAdaptiveOGD


class MatchedTree:
    def __init__(self, training="residual", readout="defensive", signal="hard",
                 rate=1., restart=0):
        if training not in {"ordinary", "residual"} or readout not in {"logistic", "defensive"}:
            raise ValueError("unknown crossed intervention")
        self.training, self.readout, self.signal = training, readout, signal
        self.rate, self.restart, self.t = rate, restart, 0
        self._reset()

    def _reset(self):
        self.weak = TreeOracle(depth=4, grace=50, output=self.signal)
        self.scalar = ScalarAdaptiveOGD()
        self.aggregation = ScalarAdaptiveOGD()
        self.calibrator = LogisticAdaGrad(2, self.rate)

    def step(self, x, y):
        if self.restart and self.t % self.restart == 0:
            self._reset()
        self.t += 1
        h = self.weak.predict(x)
        if self.readout == "logistic":
            result = self.calibrator.step(np.array([1., h]), y)
            score = result["score"]
        else:
            theta, coefficient = self.scalar.predict(), self.aggregation.predict()
            score = DefensiveBooster._root(.5*(1+coefficient)*h, .5*(1-coefficient)*theta)
            r = y-score
            self.aggregation.update_gain(.5*(h*r-theta*score*r))
            self.scalar.update_gain(score*r)
        self.weak.update_gain(x, y-score if self.training == "residual" else y)
        return _round_result("matched_tree", score, y, {"h_hat": h})


def drift_data(name, rounds, seed):
    rng = np.random.default_rng(seed)
    values = rng.uniform(-1, 1, (rounds, 12))
    changes = [3701, 7319, 11213]
    phase = np.searchsorted(changes, np.arange(rounds), side="right")
    bands = np.where(abs(values) < .5, 1, -1)
    if name in {"stationary", "sign"}:
        score = bands[:, :3].sum(axis=1)
        if name == "sign":
            score *= np.where(phase % 2, -1, 1)
    elif name == "coordinates":
        score = np.array([bands[t, 3*(phase[t] % 4):3*(phase[t] % 4)+3].sum()
                          for t in range(rounds)])
    else:
        raise ValueError(name)
    y = np.where(score > 0, 1, -1)
    X = [{f"x{j}": float(value) for j, value in enumerate(row)} for row in values]
    return X, y, dict(change_points=[] if name == "stationary" else changes,
                      generator=name, seed=seed, rounds=rounds)


def specifications():
    specs = []
    for signal in ["hard", "soft"]:
        for training in ["ordinary", "residual"]:
            for readout in ["defensive", "logistic"]:
                for restart in [0, 1000, 3000]:
                    for rate in ([.1, 1., 3.] if readout == "logistic" else [1.]):
                        specs.append(dict(training=training, readout=readout, signal=signal,
                                          restart=restart, rate=rate))
    return specs


def group(spec):
    return "_".join([spec["training"], spec["readout"], spec["signal"],
                     "restart" if spec["restart"] else "unrestarted"])

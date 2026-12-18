"""Matched adaptation controls and finite nonlinear mixed-regime streams."""

import numpy as np

from .algorithms import _round_result
from .revision_baselines import AdaptiveSquaredRegressor, LogisticAdaGrad
from .weak_learners import DyadicAdaptMLProd


class DyadicSquaredRegressor:
    """Dyadic copies of direct squared OGD, with the same interval aggregator.

    Each base learner updates its own unclipped squared objective. The mixture
    receives the bounded linearized loss at its own forecast. This is a direct
    adaptive control, not the Defensive Booster and not a calibration claim.
    """

    def __init__(self, dimension, horizon, radius=1.):
        self.meta = DyadicAdaptMLProd(horizon)
        self.radius = radius
        self.weights = np.zeros((self.meta.num_active_specialists, dimension))
        self.variance = np.full(self.meta.num_active_specialists, 4.)

    def step(self, x, y):
        reset = self.meta.start_round()
        self.weights[reset] = 0.
        self.variance[reset] = 4.
        raw = np.sum(self.weights*x[None, :], axis=1)
        score = self.meta.aggregate(np.clip(raw, -1., 1.))
        gradients = (raw-y)[:, None]*x[None, :]
        self.weights -= (.5*self.radius/np.sqrt(self.variance))[:, None]*gradients
        norms = np.linalg.norm(self.weights, axis=1)
        self.weights /= np.maximum(1., norms/self.radius)[:, None]
        self.variance += np.sum(gradients**2, axis=1)
        self.meta.update(y-score)
        return _round_result("dyadic_squared", score, y)


class RestartedDirect:
    """Periodic full restarts, independent of hidden regime boundaries."""

    def __init__(self, dimension, family, parameter, period):
        self.dimension, self.family = dimension, family
        self.parameter, self.period, self.t = parameter, period, 0
        self.model = None

    def step(self, x, y):
        if self.t % self.period == 0:
            self.model = (LogisticAdaGrad(self.dimension, self.parameter)
                          if self.family == "logistic"
                          else AdaptiveSquaredRegressor(self.dimension, self.parameter))
        self.t += 1
        return self.model.step(x, y)


def mixed_data(rounds, seed):
    rng = np.random.default_rng(seed)
    raw = rng.uniform(-1, 1, (rounds, 12))
    planted = np.where(abs(raw) < .5, 1., -1.)
    bands = [(-.5, .5), (-.75, .25), (-.25, .75), (-.25, .25), (-.75, .75)]
    X = np.column_stack([np.ones(rounds)] + [
        np.where((raw[:, j] > lo) & (raw[:, j] < hi), 1., -1.)
        for j in range(12) for lo, hi in bands])
    hiding = np.random.default_rng(seed+100000)
    X = X[:, hiding.permutation(X.shape[1])] * hiding.choice([-1., 1.], X.shape[1])
    boundaries = np.array([0, 3701, 8083, 12437, 17891, 23513, 30000])*rounds//30000
    regimes = ["majority", "probabilities", "coins"]*2
    probability = np.empty(rounds)
    phases = []
    for phase, (lo, hi, regime) in enumerate(zip(boundaries[:-1], boundaries[1:], regimes)):
        if phase < 3:
            signal = planted[lo:hi, :3].sum(axis=1)
        elif regime == "majority":
            signal = -planted[lo:hi, 3:6].sum(axis=1)
        else:
            signal = -planted[lo:hi, 6:9].sum(axis=1)
        probability[lo:hi] = ((signal > 0).astype(float) if regime == "majority"
                              else .5+.1*signal if regime == "probabilities" else .5)
        phases.append(dict(phase=phase, start=int(lo), end=int(hi), regime=regime))
    y = np.where(rng.random(rounds) < probability, 1, -1)
    return X, y, probability, dict(phases=phases, base_dimension=X.shape[1],
            initialization_end=max(1, rounds//30), validation_end=int(boundaries[3]),
            note="Validation sees one phase of each kind; test phases change relevant coordinates. "
                 "Models do not receive phases/boundaries and do not reset at validation end.")


def interval_diagnostic(X, y, scores, truth, lo, hi):
    r, mu = y[lo:hi]-scores[lo:hi], scores[lo:hi]
    mass = float(np.sum(abs(r))/2)
    correlation = float(np.max(abs(X[lo:hi].T @ r)))
    return dict(start=lo, end=hi, brier=float(np.mean(r*r)/4),
                probability_mse=float(np.mean(((mu+1)/2-truth[lo:hi])**2)),
                expected_bayes_brier=float(np.mean(truth[lo:hi]*(1-truth[lo:hi]))),
                randomized_error=mass/(hi-lo), density=mass/(hi-lo),
                edge=correlation/(2*mass) if mass > 0 else None,
                multiaccuracy=correlation/(hi-lo),
                self_orthogonality=float(abs(mu @ r)/(hi-lo)))

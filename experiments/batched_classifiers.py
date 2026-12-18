"""Batched finite-Hedge implementations of the mixed-stream classification boosters."""

import math

import numpy as np

from .algorithms import OnlineBBM, _round_result
from .weak_learners import clip_unit, project_simplex, sign_pm


class BatchedFiniteClassifierBoost:
    """Each row owns one weak learner; only the current rule outputs are shared."""

    def __init__(self, spec, dimension):
        self.family = spec["family"]
        self.count = n = spec["N"]
        self.logw = np.zeros((n, 2 * dimension))
        self.t = 0
        if self.family == "osboost":
            self.gamma = spec["gamma"]
            self.theta = self.gamma / (2 + self.gamma)
            self.alpha = np.ones(n) / n
        elif self.family == "bbm":
            # Reuse the reference binomial weights, including out-of-support zeros.
            source = OnlineBBM(lambda: None, n, spec["gamma"])
            self.remaining = np.arange(n - 1, -1, -1)
            self.table = np.zeros((n, n + 1))
            for i, rem in enumerate(self.remaining):
                for k in range(rem + 1):
                    self.table[i, k] = math.exp(source._log_pmf[rem][k] - source._log_pmf_max[rem])
            self.stages = np.arange(n)
        elif self.family == "adaboost_ol":
            self.alpha = np.zeros(n)
            self.log_expert_weights = np.zeros(n)
        else:
            raise ValueError(self.family)

    def step(self, x, y):
        self.t += 1
        values = np.where(np.concatenate((x, -x)) >= 0, 1., -1.)
        # Rows were already centered after the preceding round.
        probs = np.exp(self.logw)
        probs /= probs.sum(axis=1, keepdims=True)
        # Stacked 1-by-d dot products preserve the reference vector-dot reduction.
        votes = (probs[:, None, :] @ values)[:, 0]
        h = np.where(votes >= 0, 1., -1.)
        z = y * h
        if self.family == "osboost":
            score = clip_unit(float(self.alpha @ h))
            if y * score < self.theta:
                self.alpha = project_simplex(self.alpha + (.5 / math.sqrt(self.t)) * y * h)
            before = np.empty_like(h)
            before[0] = 0.
            np.cumsum((z - self.theta)[:-1], out=before[1:])
            weight = np.float_power(1. - self.gamma, .5 * np.maximum(before, 0.))
            extra = {"mean_smooth_weight": weight.mean()}
        elif self.family == "bbm":
            score = float(sign_pm(float(h.sum())))
            before = np.cumsum(z, dtype=int) - z.astype(int)
            k = (self.remaining - before + 1) // 2
            # The last column is a zero sentinel for impossible vote totals.
            weight = self.table[self.stages, np.where((k < 0) | (k > self.remaining), self.count, k)]
            extra = {"mean_bbm_weight": weight.mean(), "bbm_margin": h.mean()}
        else:
            prefixes = np.cumsum(self.alpha * h)
            signs = np.where(prefixes >= 0., 1., -1.)
            expert = np.exp(self.log_expert_weights)
            score = float((expert / expert.sum()) @ signs)
            margin = y * prefixes
            # Evaluate the scalar libm exponential used by the reference OGD
            # update. One last-bit change can break a later tied prefix vote.
            e = np.fromiter(map(math.exp, -np.abs(margin)), float, self.count)
            grad_weight = np.where(margin >= 0., e, 1.) / (1. + e)
            weight = np.empty_like(grad_weight)
            weight[0], weight[1:] = .5, grad_weight[:-1]
            self.alpha = np.clip(self.alpha + (4. / math.sqrt(self.t)) * z * grad_weight, -2., 2.)
            self.log_expert_weights -= signs != y
            self.log_expert_weights -= self.log_expert_weights.max()
            extra = {"mean_importance_weight": weight.mean(), "mean_abs_alpha": np.abs(self.alpha).mean()}

        self.logw -= (.5 * weight)[:, None] * (values != y)
        self.logw -= self.logw.max(axis=1, keepdims=True)
        return _round_result(self.family, score, y, extra)

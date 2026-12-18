"""Direct logistic learners under the same dyadic Brier-loss aggregator."""

import numpy as np
from scipy.special import expit

from .algorithms import _round_result
from .weak_learners import DyadicAdaptMLProd


class DyadicLogisticRegressor:
    def __init__(self, dimension, horizon, rate=.3):
        self.meta = DyadicAdaptMLProd(horizon)
        self.rate = rate
        self.weights = np.zeros((self.meta.num_active_specialists, dimension))
        self.gradient_squares = np.zeros_like(self.weights)

    def step(self, x, y):
        reset = self.meta.start_round()
        self.weights[reset] = 0.
        self.gradient_squares[reset] = 0.
        probabilities = expit(np.sum(self.weights*x[None, :], axis=1))
        score = self.meta.aggregate(2*probabilities-1)
        gradients = (probabilities-(y+1)/2)[:, None]*x[None, :]
        self.gradient_squares += gradients*gradients
        self.weights -= self.rate*gradients/(np.sqrt(self.gradient_squares)+1e-8)
        self.meta.update(y-score)
        return _round_result("dyadic_logistic", score, y)

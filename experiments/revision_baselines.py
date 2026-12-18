"""Additional online controls for the ICLR review experiments.

All step methods predict before incorporating the supplied outcome. Outcomes
and returned scores use [-1, 1], as in the original experiment code.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.special import expit

from .algorithms import _round_result
from .weak_learners import FiniteSecondOrderLinearOracle


class ScaledFiniteOracle(FiniteSecondOrderLinearOracle):
    """Tune the adaptive entropy-FTRL rate while retaining its 1/4 cap."""

    def __init__(self, base_dim: int, rate_multiplier: float = 1.0):
        super().__init__(base_dim)
        if rate_multiplier <= 0:
            raise ValueError("rate multiplier must be positive")
        self.rate_multiplier = rate_multiplier

    @property
    def eta(self) -> float:
        return min(self.max_eta, self.rate_multiplier * math.sqrt(self.log_n / self.variance))


@dataclass
class RecursiveRidge:
    """Online ridge or Vovk's Aggregating Algorithm for Regression (VAW).

    Ridge predicts x_t' A_{t-1}^{-1} b_{t-1}; VAW predicts
    x_t' (A_{t-1}+x_t x_t')^{-1} b_{t-1}. Both update on the
    unmodified outcome, even when their forecasts are clipped.

    Source: Vovk, Competitive On-Line Linear Regression, Section 2:
    https://papers.neurips.cc/paper/1419-competitive-on-line-linear-regression.pdf
    """

    dim: int
    regularization: float = 1.0
    forward: bool = False
    name: str = "ridge"

    def __post_init__(self) -> None:
        if self.dim < 1 or self.regularization <= 0:
            raise ValueError("dimension and regularization must be positive")
        self.inverse = np.eye(self.dim) / self.regularization
        self.weights = np.zeros(self.dim)

    def step(self, x: np.ndarray, y: float) -> dict:
        # Avoid spurious floating-point flags from macOS BLAS matrix-vector calls.
        v = np.einsum("ij,j->i", self.inverse, x)
        denominator = 1.0 + float(x @ v)
        if not np.isfinite(denominator) or denominator < 1.0 - 1e-8:
            raise FloatingPointError("ridge inverse lost positive definiteness")
        raw = float(self.weights @ x)
        prediction = raw / denominator if self.forward else raw
        self.weights += (float(y) - raw) * v / denominator
        self.inverse -= np.outer(v, v) / denominator
        return _round_result(self.name, float(np.clip(prediction, -1, 1)), y)


@dataclass
class LogisticAdaGrad:
    """Diagonal AdaGrad on logistic loss plus (l2/2)||w||^2.

    No norm constraint. The signed forecast is 2*sigmoid(w'x)-1.
    The adaptive update follows the diagonal method of Duchi, Hazan, Singer:
    https://jmlr.org/papers/v12/duchi11a.html
    """

    dim: int
    learning_rate: float = 0.3
    l2: float = 0.0
    name: str = "logistic"

    def __post_init__(self) -> None:
        if self.dim < 1 or self.learning_rate <= 0 or self.l2 < 0:
            raise ValueError("invalid logistic parameters")
        self.weights = np.zeros(self.dim)
        self.gradient_squares = np.zeros(self.dim)

    def step(self, x: np.ndarray, y: float) -> dict:
        if y not in (-1, 1):
            raise ValueError("logistic baseline requires binary outcomes")
        probability = float(expit(self.weights @ x))
        gradient = (probability - 0.5 * (y + 1.0)) * x + self.l2 * self.weights
        self.gradient_squares += gradient * gradient
        self.weights -= self.learning_rate * gradient / (
            np.sqrt(self.gradient_squares) + 1e-8
        )
        return _round_result(self.name, 2.0 * probability - 1.0, y)


@dataclass
class AdaptiveSquaredRegressor:
    """Adaptive projected OGD on the *unclipped* squared-loss objective.

    Only the forecast is clipped. This permits norm-flexible controls without
    silently differentiating the flat tails of a clipped prediction rule.
    """

    dim: int
    radius: float = 1.0
    name: str = "squared_ogd"

    def __post_init__(self) -> None:
        if self.dim < 1 or self.radius <= 0:
            raise ValueError("dimension and radius must be positive")
        self.weights = np.zeros(self.dim)
        self.variance = 4.0

    def step(self, x: np.ndarray, y: float) -> dict:
        raw = float(self.weights @ x)
        gradient = (raw - float(y)) * x
        self.weights -= (0.5 * self.radius / math.sqrt(self.variance)) * gradient
        norm = float(np.linalg.norm(self.weights))
        if norm > self.radius:
            self.weights *= self.radius / norm
        self.variance += float(gradient @ gradient)
        return _round_result(self.name, float(np.clip(raw, -1, 1)), y)


@dataclass
class BatchedLinearOGB:
    """Numerically equivalent OGB with batched linear-oracle operations.

    Partial forecasts remain sequential across stages; oracle predictions and
    updates are matrix operations. Tests compare forecasts and every state
    against OnlineGradientBoosting with LinearSecondOrderOracle.
    """

    dim: int
    n_learners: int
    eta: float
    name: str = "ogb"
    oracle_rate: float = 1.0

    def __post_init__(self) -> None:
        if self.n_learners < 1 or not 1.0 / self.n_learners <= self.eta <= 1.0:
            raise ValueError("OGB requires N >= 1 and eta in [1/N, 1]")
        if self.oracle_rate <= 0:
            raise ValueError("oracle rate multiplier must be positive")
        self.weights = np.zeros((self.n_learners, self.dim))
        self.variance = np.full(self.n_learners, 4.0)
        self.sigma = np.zeros(self.n_learners)
        self.t = 0

    def step(self, x: np.ndarray, y: float) -> dict:
        self.t += 1
        predictions = np.clip(np.einsum("ij,j->i", self.weights, x), -1.0, 1.0)
        previous = np.empty(self.n_learners)
        current = 0.0
        for i in range(self.n_learners):
            previous[i] = current
            current = min(1.0, max(-1.0,
                (1.0 - self.sigma[i] * self.eta) * current
                + self.eta * predictions[i]))
        gradients = 2.0 * (previous - float(y))
        coefficients = -0.25 * gradients
        self.weights += (0.5 * self.oracle_rate * coefficients / np.sqrt(self.variance))[:, None] * x
        norms = np.linalg.norm(self.weights, axis=1)
        self.weights /= np.maximum(1.0, norms)[:, None]
        self.variance += coefficients * coefficients * float(x @ x)
        self.sigma = np.clip(
            self.sigma + gradients * previous / (4.0 * math.sqrt(self.t)), 0, 1
        )
        return _round_result(self.name, current, y)

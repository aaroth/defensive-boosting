"""Small, explicitly labeled ablations and optimized finite-class controls."""

from __future__ import annotations

import math
import sys
import types

import numpy as np

from .algorithms import _round_result
from .weak_learners import FiniteSecondOrderLinearOracle


class MultiaccuracyOnly:
    """Hard-forecast ablation, with neither scalar learner."""

    def __init__(self, dimension):
        self.weak = FiniteSecondOrderLinearOracle(dimension)

    def step(self, x, y):
        h = self.weak.predict(x)
        score = 1.0 if h >= 0 else -1.0
        self.weak.update_gain(x, y - score)
        return _round_result("multiaccuracy_only", score, y, {"h_hat": h})


class BatchedFiniteOGB:
    """Same updates as OGB with finite entropy-FTRL oracles; shared input values."""

    def __init__(self, dimension, count, eta):
        self.gains = np.zeros((count, 2 * dimension))
        self.variance = np.full(count, 4.0)
        self.sigma = np.zeros(count)
        self.log_n = math.log(2 * dimension)
        self.eta = eta
        self.t = 0

    def step(self, x, y):
        self.t += 1
        values = np.concatenate([x, -x])
        rates = np.minimum(.25, np.sqrt(self.log_n / self.variance))
        logits = self.gains * rates[:, None]
        logits -= np.max(logits, axis=1, keepdims=True)
        weights = np.exp(logits)
        weights /= np.sum(weights, axis=1, keepdims=True)
        predictions = np.clip(np.sum(weights * values[None, :], axis=1), -1, 1)
        previous = np.empty(len(self.sigma))
        score = 0.0
        for i, h in enumerate(predictions):
            previous[i] = score
            score = min(1., max(-1., (1-self.sigma[i]*self.eta)*score+self.eta*h))
        gradients = 2 * (previous - y)
        coefficients = -.25 * gradients
        self.gains += coefficients[:, None] * values[None, :]
        self.variance += coefficients**2
        self.sigma = np.clip(self.sigma + gradients * previous / (4*math.sqrt(self.t)), 0, 1)
        return _round_result("ogb", score, y)


def state_bytes(obj):
    """Estimate retained Python/NumPy state, deduplicated; not process RSS.

    Excludes executable definitions and modules. Call on an algorithm without
    the dataset or trace as attributes. A NumPy view counts its base once.
    """
    seen = set()

    def visit(value):
        if id(value) in seen or isinstance(value, (types.FunctionType, types.MethodType,
                                                  types.ModuleType, type)):
            return 0
        seen.add(id(value))
        size = sys.getsizeof(value)
        if isinstance(value, np.ndarray):
            return size + (visit(value.base) if value.base is not None else 0)
        if isinstance(value, dict):
            return size + sum(visit(k) + visit(v) for k, v in value.items())
        if isinstance(value, (list, tuple, set, frozenset)):
            return size + sum(visit(v) for v in value)
        if hasattr(value, "__dict__"):
            size += visit(vars(value))
        for cls in type(value).__mro__:
            slots = cls.__dict__.get("__slots__", ())
            for slot in ([slots] if isinstance(slots, str) else slots):
                if slot not in {"__dict__", "__weakref__"} and hasattr(value, slot):
                    size += visit(getattr(value, slot))
        return size

    return visit(obj)

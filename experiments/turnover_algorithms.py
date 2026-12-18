"""Calendar-shift diagnostics and a vectorized dyadic OGB comparator."""

import math

import numpy as np

from .algorithms import _round_result
from .mechanism_algorithms import BatchedFiniteOGB
from .run_followup import build as build_original
from .weak_learners import DyadicAdaptMLProd


class DiagnosticDyadic(DyadicAdaptMLProd):
    """Shift the fixed interval calendar, optionally retaining pre-update data."""

    def __init__(self, horizon, offset=0, recording=False):
        super().__init__(horizon + offset)
        self.round = offset
        self.recording = recording
        self.observation = None
        self.first = True

    def start_round(self):
        resets = super().start_round()
        # Intervals crossing the observation origin start with no past data.
        if self.first:
            resets[:] = True
            self.first = False
        return resets

    def aggregate(self, predictions):
        score = super().aggregate(predictions)
        if self.recording:
            self.observation = dict(
                weights=self.last_mixture_weights.copy(),
                predictions=np.array(predictions, copy=True),
                resets=self.last_reset_mask.copy(),
                rates=self._learning_rates.copy(),
                excess_variances=self.excess_variances.copy(),
            )
        return score


class DyadicFiniteOGB:
    """Independent complete OGB ensembles, aggregated on their Brier gradients.

    The first array dimension indexes intervals, the second boosting stages.
    Every ensemble trains on its own stage residuals. Only the outer mixture
    uses the residual of its combined forecast.
    """

    def __init__(self, dimension, horizon, count, eta, offset=0, recording=False):
        self.meta = DiagnosticDyadic(horizon, offset, recording)
        copies = self.meta.num_active_specialists
        self.gains = np.zeros((copies, count, 2 * dimension))
        self.variance = np.full((copies, count), 4.)
        self.sigma = np.zeros((copies, count))
        self.ages = np.zeros(copies, dtype=np.int64)
        self.log_n, self.eta = math.log(2 * dimension), eta

    def step(self, x, y):
        reset = self.meta.start_round()
        self.gains[reset] = 0.
        self.variance[reset] = 4.
        self.sigma[reset] = 0.
        self.ages[reset] = 0
        self.ages += 1
        values = np.concatenate([x, -x])
        rates = np.minimum(.25, np.sqrt(self.log_n / self.variance))
        logits = self.gains * rates[:, :, None]
        logits -= np.max(logits, axis=2, keepdims=True)
        weights = np.exp(logits)
        weights /= np.sum(weights, axis=2, keepdims=True)
        predictions = np.clip(np.sum(weights * values[None, None, :], axis=2), -1., 1.)
        previous = np.empty_like(self.sigma)
        scores = np.zeros(len(self.ages))
        for i in range(self.sigma.shape[1]):
            previous[:, i] = scores
            scores = np.minimum(1., np.maximum(-1.,
                (1-self.sigma[:, i]*self.eta)*scores + self.eta*predictions[:, i]))
        score = self.meta.aggregate(scores)
        gradients = 2 * (previous-y)
        coefficients = -.25 * gradients
        self.gains += coefficients[:, :, None] * values[None, None, :]
        self.variance += coefficients**2
        self.sigma = np.clip(self.sigma + gradients * previous /
                             (4*np.sqrt(self.ages[:, None])), 0., 1.)
        self.meta.update(y-score)
        return _round_result("dyadic_ogb", score, y)


def build(spec, dimension, horizon, recording=False):
    family, offset = spec["family"], spec.get("offset", 0)
    if family == "dyadic_ogb":
        return DyadicFiniteOGB(dimension, horizon, spec["N"], spec["eta"], offset, recording)
    if family == "ogb":
        return BatchedFiniteOGB(dimension, spec["N"], spec["eta"])
    model = build_original(spec, dimension, horizon+offset)
    components = ([model.weak, model.scalar, model.aggregation]
                  if family == "adaptive_defensive" else [model])
    for component in components:
        if hasattr(component, "meta"):
            component.meta = DiagnosticDyadic(horizon, offset, recording)
    return model


def observations(model):
    components = ({"weak": model.weak, "scalar": model.scalar,
                   "aggregation": model.aggregation}
                  if hasattr(model, "weak") and hasattr(model.weak, "meta")
                  else {"forecast": model})
    result = {}
    for name, component in components.items():
        if not hasattr(component, "meta") or component.meta.observation is None:
            continue
        for key, value in component.meta.observation.items():
            result[name+"_"+key] = value
        if hasattr(component, "weights"):
            result[name+"_post_weight_norm"] = np.linalg.norm(component.weights, axis=1)
        if hasattr(component, "gradient_squares"):
            result[name+"_post_gradient_norm"] = np.sqrt(np.sum(component.gradient_squares, axis=1))
            result[name+"_post_median_step"] = np.median(
                component.rate/(np.sqrt(component.gradient_squares)+1e-8), axis=1)
    return result

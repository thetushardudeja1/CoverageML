"""Prediction of line-hit probabilities and runtimes on unseen configurations (Section IV)."""
from dataclasses import dataclass

import numpy as np

from .data import START_UP, TIME_LIMIT


@dataclass(frozen=True)
class Parameters:
    """Constants of the method. They were fixed on the development workloads."""
    alpha: float = 0.35              # weight of the runtime in the selection rule, Eq. (8)
    kernel_width: float = 1.0        # width of the similarity kernel, Eq. (1)
    epsilon: float = 0.02            # weight of distant configurations, Eqs. (1) and (3)
    ratio_limit: float = 3.0         # upper limit of the configuration ratio, Eq. (3)
    prior: float = 0.3               # probability of lines that exist only in the new build, Eq. (4)
    miss_factor: float = 0.9         # weight reduction of a line that was not hit, Eq. (9)
    limit_factor: float = 3.0        # stop a test after this multiple of its predicted time
    limit_minimum: float = 1.0       # but not before this many seconds
    use_configuration_model: bool = True
    use_prior: bool = True
    use_runtime: bool = True


def _similarity(a, b, p):
    distance = ((a.features[:, None] - b.features[None]) ** 2).sum(axis=2)
    return np.exp(-distance / (2 * p.kernel_width * p.kernel_width)) + p.epsilon


def _workload_weights(candidates, training, p):
    same = candidates.workload[:, None] == training.workload[None]
    return same * _similarity(candidates, training, p)


def predict_line_hits(candidates, training, presence, p=Parameters()):
    """Probability that each candidate hits each line, Eqs. (1) to (4)."""
    weights = _workload_weights(candidates, training, p)
    norm = weights.sum(axis=1)
    hits = training.coverage.astype(float)
    probability = weights @ hits / norm[:, None]

    if p.use_configuration_model:
        near_target = _similarity(candidates, training, p)
        near_target = near_target @ hits / near_target.sum(axis=1)[:, None]
        near_training = _similarity(training, training, p)
        near_training = near_training @ hits / near_training.sum(axis=1)[:, None]
        reference = weights @ near_training / norm[:, None]
        ratio = np.clip((near_target + p.epsilon) / (reference + p.epsilon), 0, p.ratio_limit)
        probability = np.clip(probability * ratio, 0, 0.999)

    if p.use_prior:
        known = np.any([presence[c] for c in set(training.configuration)], axis=0)
        new = np.array([presence[c] & ~known for c in candidates.configuration])
        probability = np.maximum(probability, p.prior * new)
    return probability


def predict_runtime(candidates, training, p=Parameters()):
    """Expected runtime in seconds of each candidate, Eqs. (5) and (6)."""
    log_time = np.log(np.maximum(training.time - START_UP, 0.02))
    size, time = [], []
    for workload in set(training.workload):
        rows = np.where(training.workload == workload)[0]
        size.append(training.log_size[rows] - training.log_size[rows].mean())
        time.append(log_time[rows] - log_time[rows].mean())
    size, time = np.concatenate(size), np.concatenate(time)
    slope = size @ time / (size @ size + 1e-3)   # the small constant avoids division by zero

    weights = _workload_weights(candidates, training, p)
    norm = weights.sum(axis=1)
    level = log_time - slope * training.log_size
    mean = weights @ level / norm
    variance = np.maximum(weights @ level ** 2 / norm - mean ** 2, 0)
    return np.minimum(START_UP + np.exp(slope * candidates.log_size + mean + variance / 2), TIME_LIMIT)

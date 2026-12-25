"""Splits into training and unseen configurations, and the cost to reach a coverage target."""
from dataclasses import dataclass

import numpy as np

from .baselines import random_order, round_robin_order, smallest_first_order
from .data import Runs, line_presence, load
from .model import Parameters, predict_line_hits, predict_runtime
from .selection import RecordedSimulator, select

TARGETS = (0.95, 0.99)
UNSEEN = 6              # unseen configurations per split; the other 12 are used for training
FIRST_SEED = 9000       # split s uses the seed FIRST_SEED + s
REPEATS = 40            # random orders per split; their median is used


@dataclass
class Split:
    training: Runs            # tests on the training configurations
    candidates: Runs          # tests on the unseen configurations, reduced inputs first
    default: Runs             # the same tests with default inputs only
    goal: np.ndarray          # lines reached by all default tests on the unseen configurations
    unseen: np.ndarray
    rng: np.random.Generator


def make_split(measure, seed, workload_set="evaluation", workloads=None):
    """Random split of the 18 configurations, optionally with a random subset of the workloads."""
    runs, tests = load(measure, workload_set)
    rng = np.random.default_rng(seed)
    names = sorted(set(runs.workload))
    if workloads is not None:
        names = rng.permutation(names)[:workloads]
    unseen = rng.permutation(sorted(set(runs.configuration)))[:UNSEEN]
    tests = tests.take(np.isin(tests.workload, names))
    new = np.isin(tests.configuration, unseen)
    default = runs.take(np.isin(runs.workload, names) & np.isin(runs.configuration, unseen)
                        & (runs.input_divisor == 1))
    return Split(tests.take(~new), tests.take(new), default, default.coverage.any(axis=0), unseen, rng)


def needed(goal, target):
    return np.ceil(target * goal.sum())


def cost_of_order(tests, order, goal, targets=TARGETS):
    """(tests, seconds) until each target is reached when tests run in a fixed order."""
    covered = np.maximum.accumulate(tests.coverage[order], axis=0)[:, goal].sum(axis=1)
    clock = np.cumsum(tests.time[order])
    result = np.full((len(targets), 2), np.inf)
    for i, target in enumerate(targets):
        if covered[-1] >= needed(goal, target):
            k = int((covered >= needed(goal, target)).argmax())
            result[i] = k + 1, clock[k]
    return result


def cost_of_steps(steps, goal, targets=TARGETS):
    """(tests, seconds) until each target is reached by an adaptive method."""
    result = np.full((len(targets), 2), np.inf)
    covered = np.zeros(len(goal), bool)
    for count, step in enumerate(steps, 1):
        covered |= step.coverage
        reached = (covered & goal).sum()
        for i, target in enumerate(targets):
            if np.isinf(result[i, 0]) and reached >= needed(goal, target):
                result[i] = count, step.clock
        if np.isfinite(result).all():
            break
    return result


def median_cost(order, tests, goal, rng, targets=TARGETS, repeats=REPEATS):
    return np.median([cost_of_order(tests, order(tests, rng), goal, targets) for _ in range(repeats)], axis=0)


def baseline_costs(split, targets=TARGETS):
    """Simple baselines. They share one random generator, so their order must not change."""
    s = split
    return {
        "Random, default inputs": median_cost(random_order, s.default, s.goal, s.rng, targets),
        "Round-robin, default inputs": median_cost(round_robin_order, s.default, s.goal, s.rng, targets),
        "Random, reduced inputs": median_cost(random_order, s.candidates, s.goal, s.rng, targets),
        "Round-robin": median_cost(round_robin_order, s.candidates, s.goal, s.rng, targets),
        "Smallest configuration first": median_cost(smallest_first_order, s.candidates, s.goal, s.rng, targets),
    }


def predict(split, p=Parameters()):
    """Line-hit probabilities and runtimes of the candidates. Uses no result of a candidate."""
    known = split.candidates.without_results()
    return (predict_line_hits(known, split.training, line_presence(), p),
            predict_runtime(known, split.training, p))


def coverageml_steps(split, p=Parameters(), seed=0, prediction=None, **options):
    probability, runtime = prediction or predict(split, p)
    return select(probability, runtime, RecordedSimulator(split.candidates), p, seed, **options)


def coverageml_cost(split, p=Parameters(), seed=0, targets=TARGETS, prediction=None):
    return cost_of_steps(coverageml_steps(split, p, seed, prediction), split.goal, targets)

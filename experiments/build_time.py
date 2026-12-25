"""Time to 99% coverage including hardware compilation (Section VI).

baseline:   six parallel builds with the default flow, then the simulations
optimized:  the same with the faster build flow
overlapped: as optimized, but tests of finished builds start at once (computed, not measured)
"""
from common import MAIN, by_measure, options, run, save, seed_of, split_tasks, spread

import numpy as np
import pandas as pd

from coverageml.baselines import random_order, round_robin_order
from coverageml.data import build_times
from coverageml.evaluation import REPEATS, cost_of_order, coverageml_steps, make_split, needed, predict

TARGET = (0.99,)


def build_seconds(measure):
    """The default flow was timed for most builds; its mean replaces the missing ones."""
    table = build_times()
    baseline = table.groupby("configuration").baseline_s.mean().fillna(table.baseline_s.mean())
    return baseline, table[table.coverage == measure].set_index("configuration").optimized_s


def overlapped(tests, order, goal, ready):
    """Run a fixed order, but skip tests while their build is not ready."""
    order, clock, covered = list(order), 0.0, np.zeros(len(goal), bool)
    while order:
        position = next((k for k, i in enumerate(order) if ready[i] <= clock), None)
        if position is None:
            clock = min(ready[i] for i in order)
            continue
        test = order.pop(position)
        clock += tests.time[test]
        covered |= tests.coverage[test]
        if (covered & goal).sum() >= needed(goal, TARGET[0]):
            return clock
    return np.inf


def final_clock(steps, goal):
    covered = np.zeros(len(goal), bool)
    for step in steps:
        covered |= step.coverage
        if (covered & goal).sum() >= needed(goal, TARGET[0]):
            return step.clock
    return np.inf


def one_split(measure, split):
    s = make_split(measure, seed_of(split))
    baseline, optimized = build_seconds(measure)
    slow, fast = baseline[s.unseen].max(), optimized[s.unseen].max()

    def totals(simulation, overlap):
        return simulation, simulation + slow, simulation + fast, overlap

    result = {}
    for name, order, tests in (("Random, default inputs", random_order, s.default),
                               ("Round-robin", round_robin_order, s.candidates)):
        ready = optimized[tests.configuration].to_numpy()
        simulation = np.median([cost_of_order(tests, order(tests, s.rng), s.goal, TARGET)[0, 1] for _ in range(REPEATS)])
        overlap = np.median([overlapped(tests, order(tests, s.rng), s.goal, ready) for _ in range(REPEATS)])
        result[name] = totals(simulation, overlap)
    prediction = predict(s)
    ready = optimized[s.candidates.configuration].to_numpy()
    result[MAIN] = totals(final_clock(coverageml_steps(s, seed=split, prediction=prediction), s.goal),
                          final_clock(coverageml_steps(s, seed=split, prediction=prediction, ready=ready), s.goal))
    return result


if __name__ == "__main__":
    args = options(__doc__).parse_args()
    tasks = split_tasks(args.splits)
    rows = []
    for measure, results in by_measure(tasks, run(one_split, tasks, args.jobs)).items():
        main = np.array([r[MAIN] for r in results])
        for method in results[0]:
            seconds = np.array([r[method] for r in results])
            for i, flow in enumerate(("simulation only", "baseline", "optimized", "overlapped")):
                rows.append({"coverage": measure, "method": method, "flow": flow, "time_s": np.median(seconds[:, i]),
                             **spread(seconds[:, i] / main[:, i], "speedup_of_coverageml")})
    save(pd.DataFrame(rows), "build_time", args.output)

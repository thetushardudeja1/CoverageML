"""Random and round-robin selection with the time limits of CoverageML (Section VI-B).

Both baselines receive the runtime prediction and the early stopping rule of
CoverageML, so the remaining difference comes from the order of the tests.
"""
from common import MAIN, by_measure, options, random_generator, run, save, seed_of, split_tasks

import numpy as np
import pandas as pd

from coverageml import Parameters
from coverageml.baselines import random_order, round_robin_order
from coverageml.evaluation import REPEATS, RecordedSimulator, cost_of_steps, coverageml_cost, make_split, predict
from coverageml.selection import Step

ORDERS = {"Random, reduced inputs": random_order, "Round-robin": round_robin_order}


def limited_steps(tests, order, runtime, p=Parameters()):
    """Simulate in a fixed order with time limits. Stopped tests are repeated in full at the end."""
    simulator, clock, stopped = RecordedSimulator(tests), 0.0, []
    for test in order:
        finished, coverage, time = simulator.run(test, max(p.limit_minimum, p.limit_factor * runtime[test]))
        clock += time
        if not finished:
            stopped.append(test)
        yield Step(test, finished, coverage, time, clock, np.nan)
    for test in stopped:
        finished, coverage, time = simulator.run(test)
        clock += time
        yield Step(test, finished, coverage, time, clock, np.nan)


def one_split(measure, split):
    s = make_split(measure, seed_of(split))
    prediction = predict(s)
    rng = random_generator(split)
    costs = {MAIN: coverageml_cost(s, Parameters(), split, prediction=prediction)}
    for name, order in ORDERS.items():
        costs[f"{name}, early stopping"] = np.median(
            [cost_of_steps(limited_steps(s.candidates, order(s.candidates, rng), prediction[1]), s.goal)
             for _ in range(REPEATS)], axis=0)
    return costs


if __name__ == "__main__":
    args = options(__doc__).parse_args()
    tasks = split_tasks(args.splits)
    rows = []
    for measure, costs in by_measure(tasks, run(one_split, tasks, args.jobs)).items():
        main = np.array([c[MAIN][1] for c in costs])            # 99% target
        for method in costs[0]:
            cost = np.array([c[method][1] for c in costs])
            ratio = cost / main                                 # improvement of CoverageML within each split
            rows.append({"coverage": measure, "compared_with": method, "tests": np.median(cost[:, 0]),
                         "time_s": np.median(cost[:, 1]), "fewer_tests": np.median(ratio[:, 0]),
                         "speedup": np.median(ratio[:, 1]), "fewer_tests_in_splits": np.mean(ratio[:, 0] > 1),
                         "faster_in_splits": np.mean(ratio[:, 1] > 1)})
    save(pd.DataFrame(rows), "early_stopping", args.output)

"""Shortest predicted runtime first (Section VI-B).

This baseline simulates the candidate with the smallest predicted runtime next. It uses the runtime model, the
candidates, the inputs and the early stopping rule of CoverageML, but no prediction of coverage.
"""
from common import MAIN, RANDOM, by_measure, options, run, save, seed_of, split_tasks, spread

import numpy as np
import pandas as pd

from coverageml import Parameters
from coverageml.baselines import random_order
from coverageml.evaluation import cost_of_steps, coverageml_cost, make_split, median_cost, predict
from early_stopping import limited_steps

NAME = "Shortest predicted runtime first"
TARGETS = (0.95, 0.99)


def one_split(measure, split):
    s = make_split(measure, seed_of(split))
    prediction = predict(s)
    random = median_cost(random_order, s.default, s.goal, s.rng)
    tie = np.random.default_rng(split).random(len(s.candidates))
    order = np.lexsort((tie, prediction[1]))
    return {RANDOM: random, NAME: cost_of_steps(limited_steps(s.candidates, order, prediction[1]), s.goal),
            MAIN: coverageml_cost(s, Parameters(), split, prediction=prediction)}


if __name__ == "__main__":
    args = options(__doc__).parse_args()
    tasks = split_tasks(args.splits)
    rows = []
    for measure, costs in by_measure(tasks, run(one_split, tasks, args.jobs)).items():
        for i, target in enumerate(TARGETS):
            main, random = (np.array([c[m][i] for c in costs]) for m in (MAIN, RANDOM))
            for method in costs[0]:
                cost = np.array([c[method][i] for c in costs])
                rows.append({"coverage": measure, "target": target, "method": method, **spread(cost[:, 0], "tests"),
                             **spread(cost[:, 1], "time_s"), **spread(random[:, 1] / cost[:, 1], "speedup_over_random"),
                             "coverageml_fewer_tests": np.median(cost[:, 0] / main[:, 0]),
                             "coverageml_speedup": np.median(cost[:, 1] / main[:, 1]),
                             "coverageml_faster_in_splits": np.mean(cost[:, 1] > main[:, 1]),
                             "time_all_splits_s": cost[:, 1].sum(), "slowest_split_s": cost[:, 1].max()})
    save(pd.DataFrame(rows), "shortest_first", args.output)

"""Sensitivity to the fixed constants, one constant changed at a time (Table IX)."""
from common import RANDOM, by_measure, compare, options, run, save, seed_of, split_tasks

from dataclasses import replace

import pandas as pd

from coverageml import Parameters
from coverageml.baselines import random_order
from coverageml.evaluation import coverageml_cost, make_split, median_cost

CHANGES = {"Complete method": {},
           "Kernel width 0.5": dict(kernel_width=0.5), "Kernel width 2": dict(kernel_width=2.0),
           "Epsilon 0.01": dict(epsilon=0.01), "Epsilon 0.04": dict(epsilon=0.04),
           "Ratio limit 1.5": dict(ratio_limit=1.5), "Ratio limit 6": dict(ratio_limit=6.0),
           "Prior 0.15": dict(prior=0.15), "Prior 0.6": dict(prior=0.6),
           "Miss factor 0.45": dict(miss_factor=0.45), "Miss factor 1": dict(miss_factor=1.0)}


def one_split(measure, split):
    s = make_split(measure, seed_of(split))
    costs = {RANDOM: median_cost(random_order, s.default, s.goal, s.rng)}
    for name, change in CHANGES.items():
        costs[name] = coverageml_cost(s, replace(Parameters(), **change), split)
    return costs


if __name__ == "__main__":
    args = options(__doc__).parse_args()
    tasks = split_tasks(args.splits)
    groups = by_measure(tasks, run(one_split, tasks, args.jobs))
    save(pd.DataFrame([{"coverage": m, **row} for m, costs in groups.items() for row in compare(costs)]),
         "sensitivity", args.output)

"""Influence of the number of training configurations and of the suite size (Fig. 8)."""
from common import RANDOM, by_measure, compare, options, run, save, seed_of, split_tasks

import numpy as np
import pandas as pd

from coverageml import Parameters
from coverageml.baselines import random_order
from coverageml.evaluation import baseline_costs, coverageml_cost, make_split, median_cost

CONFIGURATIONS = (1, 2, 3, 4, 6, 8, 12)
SUITE_SIZES = (10, 20, 35, 49)
SUITE_SEED = 220000
SUITE_TARGETS = (0.95, 0.98, 0.99, 0.995)
ALPHAS = (0.35, 0.0)


def fewer_configurations(measure, split):
    s = make_split(measure, seed_of(split), workloads=17)
    costs = baseline_costs(s)
    order = s.rng.permutation(sorted(set(s.training.configuration)))
    full = s.training
    for count in CONFIGURATIONS:
        s.training = full.take(np.isin(full.configuration, order[:count]))
        for alpha in ALPHAS:
            costs[f"{count} training configurations, alpha={alpha:g}"] = coverageml_cost(s, Parameters(alpha=alpha), split)
    return costs


def suite(measure, split, size):
    s = make_split(measure, SUITE_SEED + split, "all", workloads=size)
    costs = {RANDOM: median_cost(random_order, s.default, s.goal, s.rng, SUITE_TARGETS)}
    for alpha in ALPHAS:
        costs[f"CoverageML (alpha={alpha:g})"] = coverageml_cost(s, Parameters(alpha=alpha), split, SUITE_TARGETS)
    return costs


if __name__ == "__main__":
    args = options(__doc__, splits=60).parse_args()
    tasks = split_tasks(args.splits)
    rows = [{"coverage": m, **row} for m, costs in by_measure(tasks, run(fewer_configurations, tasks, args.jobs)).items()
            for row in compare(costs)]
    save(pd.DataFrame(rows), "training_configurations", args.output)

    rows, splits = [], min(args.splits, 40)
    for size in SUITE_SIZES:
        tasks = split_tasks(splits, size)
        for measure, costs in by_measure(tasks, run(suite, tasks, args.jobs)).items():
            rows += [{"workloads": size, "coverage": measure, **row} for row in compare(costs, targets=SUITE_TARGETS)]
    save(pd.DataFrame(rows), "suite_size", args.output)

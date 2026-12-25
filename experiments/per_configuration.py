"""Closure of every unseen configuration at a separate target (Table V)."""
from common import MAIN, RANDOM, by_measure, compare, options, random_generator, run, save, seed_of, split_tasks

import numpy as np
import pandas as pd

from coverageml import Parameters
from coverageml.baselines import random_order
from coverageml.evaluation import REPEATS, cost_of_order, coverageml_cost, make_split, median_cost, predict


def random_baselines(s, split):
    """Cost of random orders: per configuration (default and reduced inputs) and cumulative.

    Tables V and VI use the same random stream, so the three are always computed together.
    """
    rng = random_generator(split)
    goals = {c: s.default.coverage[s.default.configuration == c].any(axis=0) for c in s.unseen}

    def summed(tests):
        parts = [(tests.take(tests.configuration == c), goals[c]) for c in s.unseen]
        return np.median([sum(cost_of_order(t, random_order(t, rng), g) for t, g in parts)
                          for _ in range(REPEATS)], axis=0)

    default, reduced = summed(s.default), summed(s.candidates)
    return goals, default, reduced, median_cost(random_order, s.default, s.goal, rng)


def one_split(measure, split):
    s = make_split(measure, seed_of(split))
    goals, default, reduced, _ = random_baselines(s, split)
    costs = {RANDOM: default, "Random, reduced inputs": reduced}
    probability, runtime = predict(s)
    for name, alpha in ((MAIN, 0.35), ("CoverageML (alpha=0)", 0.0)):
        total = 0
        for c in s.unseen:
            rows = s.candidates.configuration == c
            part = type(s)(s.training, s.candidates.take(rows), None, goals[c], None, None)
            total = total + coverageml_cost(part, Parameters(alpha=alpha), split,
                                            prediction=(probability[rows], runtime[rows]))
        costs[name] = total
    return costs


if __name__ == "__main__":
    args = options(__doc__).parse_args()
    tasks = split_tasks(args.splits)
    groups = by_measure(tasks, run(one_split, tasks, args.jobs))
    save(pd.DataFrame([{"coverage": m, **row} for m, costs in groups.items() for row in compare(costs)]),
         "per_configuration", args.output)

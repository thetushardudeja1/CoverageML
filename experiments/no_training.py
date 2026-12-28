"""Ranking without any earlier RTL coverage on the ten evaluation kernels with a kernel binary (Table XII, Section VI-G)."""
from common import RANDOM, by_measure, compare, options, run, save, split_tasks

import numpy as np
import pandas as pd

from coverageml.baselines import random_order, round_robin_order
from coverageml.data import line_presence
from coverageml.evaluation import RecordedSimulator, UNSEEN, cost_of_steps, load, median_cost
from coverageml.no_training import instruction_types, select_without_training

SEED = 700000
REPEATS = 30


def one_split(measure, split):
    runs, tests = load(measure)
    instructions = instruction_types()
    rng = np.random.default_rng(SEED + 9000 + split)
    unseen = rng.permutation(sorted(set(runs.configuration)))[:UNSEEN]
    default = runs.take(np.isin(runs.workload, list(instructions)) & (runs.input_divisor == 1)
                        & np.isin(runs.configuration, unseen))
    candidates = tests.take(np.isin(tests.workload, list(instructions)) & np.isin(tests.configuration, unseen))
    goal = default.coverage.any(axis=0)
    costs = {RANDOM: median_cost(random_order, default, goal, rng, repeats=REPEATS),
             "Random, reduced inputs": median_cost(random_order, candidates, goal, rng, repeats=REPEATS),
             "Round-robin": median_cost(round_robin_order, candidates, goal, rng, repeats=REPEATS)}
    steps = select_without_training(candidates.without_results(), line_presence(), instructions,
                                    RecordedSimulator(candidates), seed=9000 + split)
    costs["Ranking without training coverage"] = cost_of_steps(steps, goal)
    return costs


if __name__ == "__main__":
    args = options(__doc__).parse_args()
    tasks = split_tasks(args.splits)
    groups = by_measure(tasks, run(one_split, tasks, args.jobs))
    save(pd.DataFrame([{"coverage": m, **row} for m, costs in groups.items() for row in compare(costs)]),
         "no_training", args.output)

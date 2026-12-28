"""Constants of the online mode, and the online mode without instruction types (Section VI-G).

The constants of Eq. (13) were chosen on the development kernels. Each one is halved
and doubled here. Without the instruction types, no kernel binary is needed and the
mode also runs on all evaluation and all development workloads.
"""
from common import RANDOM, by_measure, compare, options, run, save, split_tasks

import numpy as np
import pandas as pd

from coverageml.baselines import random_order, round_robin_order
from coverageml.data import line_presence
from coverageml.evaluation import RecordedSimulator, UNSEEN, cost_of_steps, load, median_cost
from coverageml.no_training import WEIGHTS, instruction_types, select_without_training
from no_training import REPEATS, SEED

VARIANTS = {"As in the paper": {}, "No instruction types": {"instruction": 0.0}}
VARIANTS.update({f"{label} x{factor:g}": {key: factor * WEIGHTS[key]} for factor in (0.5, 2.0)
                 for key, label in (("new_line", "New lines"), ("unfinished", "Unfinished workload"),
                                    ("distance", "Distance"))})
SETS = {"evaluation kernels": "evaluation", "evaluation": "evaluation", "development": "development"}


def one_split(measure, split, workloads):
    runs, tests = load(measure, SETS[workloads])
    if workloads == "evaluation kernels":
        instructions, variants = instruction_types(), VARIANTS
    else:
        instructions = {name: np.zeros(1, bool) for name in set(runs.workload)}
        variants = {"No instruction types": VARIANTS["No instruction types"]}
    rng = np.random.default_rng(SEED + 9000 + split)
    unseen = rng.permutation(sorted(set(runs.configuration)))[:UNSEEN]
    default = runs.take(np.isin(runs.workload, list(instructions)) & (runs.input_divisor == 1)
                        & np.isin(runs.configuration, unseen))
    candidates = tests.take(np.isin(tests.workload, list(instructions)) & np.isin(tests.configuration, unseen))
    goal = default.coverage.any(axis=0)
    costs = {RANDOM: median_cost(random_order, default, goal, rng, repeats=REPEATS),
             "Random, reduced inputs": median_cost(random_order, candidates, goal, rng, repeats=REPEATS),
             "Round-robin": median_cost(round_robin_order, candidates, goal, rng, repeats=REPEATS)}
    for name, change in variants.items():
        steps = select_without_training(candidates.without_results(), line_presence(), instructions,
                                        RecordedSimulator(candidates), seed=9000 + split, weights={**WEIGHTS, **change})
        costs[name] = cost_of_steps(steps, goal)
    return costs


if __name__ == "__main__":
    args = options(__doc__).parse_args()
    rows = []
    for workloads in SETS:
        tasks = split_tasks(args.splits, workloads)
        for measure, costs in by_measure(tasks, run(one_split, tasks, args.jobs)).items():
            rows += [{"workloads": workloads, "coverage": measure, **row} for row in compare(costs)
                     if row["target"] == 0.99]
    save(pd.DataFrame(rows), "no_training_sensitivity", args.output)

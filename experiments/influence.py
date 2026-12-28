"""Influence of single workloads and configurations, and baselines that know which tests pass (Section VI-B).

Each workload or configuration is removed from the dataset in turn, and the 100 splits are repeated without it.
influence_summary.csv contains the range of the medians and a 95% interval of the geometric mean speedup. The
interval uses the sum of the two jackknife variances of its logarithm, over workloads and over configurations.
"""
from common import MAIN, by_measure, options, random_generator, run, save, seed_of

import numpy as np
import pandas as pd

from coverageml import evaluation
from coverageml.baselines import random_order, round_robin_order
from coverageml.data import load
from coverageml.evaluation import baseline_costs, coverageml_cost, make_split, median_cost

TARGET = (0.99,)


def one_split(measure, split, kind, name):
    def reduced(measure, workload_set="evaluation"):
        return tuple(r.take(getattr(r, kind) != name) for r in load(measure, workload_set)) if kind != "none" \
            else load(measure, workload_set)
    evaluation.load = reduced
    try:
        s, rng = make_split(measure, seed_of(split)), random_generator(split)
    finally:
        evaluation.load = load
    passing = s.candidates.take(s.candidates.passed)
    simple = baseline_costs(s, TARGET)              # the same random orders as in closure.py
    costs = {"Random": simple["Random, default inputs"], "Round-robin": simple["Round-robin"],
             "Random, passing tests only": median_cost(random_order, passing, s.goal, rng, TARGET),
             "Round-robin, passing tests only": median_cost(round_robin_order, passing, s.goal, rng, TARGET)}
    main = coverageml_cost(s, seed=split, targets=TARGET)
    return {k: (v / main)[0] for k, v in costs.items()}


if __name__ == "__main__":
    args = options(__doc__).parse_args()
    _, tests = load("total", "evaluation")
    cases = [("none", "")] + [(k, n) for k in ("workload", "configuration") for n in sorted(set(getattr(tests, k)))]
    rows = []
    tasks = [(m, i, *c) for m in ("total", "post_reset") for c in cases for i in range(args.splits)]
    results = dict(zip(tasks, run(one_split, tasks, args.jobs)))
    for m in ("total", "post_reset"):
        for c in cases:
            group = [results[(m, i, *c)] for i in range(args.splits)]
            for reference in group[0]:
                ratio = np.array([g[reference] for g in group])
                rows.append({"coverage": m, "removed": c[0], "name": c[1], "compared_with": reference,
                             "fewer_tests": np.median(ratio[:, 0]), "speedup": np.median(ratio[:, 1]),
                             "speedup_geometric_mean": np.exp(np.log(ratio[:, 1]).mean()),
                             "faster_in_splits": np.mean(ratio[:, 1] > 1)})
    table = pd.DataFrame(rows)
    save(table, "influence", args.output)

    rows = []
    for (m, reference), group in table.groupby(["coverage", "compared_with"], sort=False):
        full = group[group.removed == "none"].iloc[0]
        row = {"coverage": m, "compared_with": reference, "fewer_tests": full.fewer_tests, "speedup": full.speedup,
               "faster_in_splits": full.faster_in_splits, "geometric_mean": full.speedup_geometric_mean}
        variance = 0
        for kind in ("workload", "configuration"):
            part = group[group.removed == kind]
            logs = np.log(part.speedup_geometric_mean)
            variance += (len(part) - 1) / len(part) * ((logs - logs.mean()) ** 2).sum()
            row.update({f"{kind}_{column}_{end}": getattr(part[column], end)()
                        for column in ("fewer_tests", "speedup") for end in ("min", "max")})
        half = 1.96 * np.sqrt(variance)
        row.update(interval_low=full.speedup_geometric_mean * np.exp(-half),
                   interval_high=full.speedup_geometric_mean * np.exp(half))
        rows.append(row)
    save(pd.DataFrame(rows), "influence_summary", args.output)

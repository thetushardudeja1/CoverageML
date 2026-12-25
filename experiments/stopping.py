"""Stopping without a known coverage target (Table VI).

The threshold was chosen on the development workloads: the lowest time among the
rules that reach 99% of the reachable lines in at least 90% of the splits.
"""
from common import by_measure, options, run, save, seed_of, split_tasks, spread

import numpy as np
import pandas as pd

from coverageml.evaluation import coverageml_steps, make_split, predict
from per_configuration import random_baselines

THRESHOLDS = (0.25, 0.5, 1, 2, 3, 5)


def one_split(measure, split, workload_set):
    s = make_split(measure, seed_of(split), workload_set)
    prediction = predict(s)
    baseline = random_baselines(s, split)[3][1]         # random selection to a known 99% target
    results = []
    for threshold in THRESHOLDS:
        covered = np.zeros(len(s.goal), bool)
        for count, step in enumerate(coverageml_steps(s, seed=split, prediction=prediction, minimum_gain=threshold), 1):
            covered |= step.coverage
        results.append((count, step.clock, (covered & s.goal).sum() / s.goal.sum(), *baseline))
    return results


if __name__ == "__main__":
    args = options(__doc__).parse_args()
    rows = []
    for workload_set in ("development", "evaluation"):
        tasks = split_tasks(args.splits, workload_set)
        for measure, results in by_measure(tasks, run(one_split, tasks, args.jobs)).items():
            for threshold, r in zip(THRESHOLDS, np.array(results).transpose(1, 0, 2)):
                tests, seconds, coverage, random_tests, random_seconds = r.T
                rows.append({"workloads": workload_set, "coverage": measure, "threshold_lines": threshold,
                             "tests": np.median(tests), "time_s": np.median(seconds),
                             "coverage_percent": 100 * np.median(coverage), "coverage_percent_min": 100 * coverage.min(),
                             "splits_at_99": np.mean(coverage >= 0.99 - 1e-9),
                             **spread(random_tests / tests, "fewer_tests"), **spread(random_seconds / seconds, "speedup")})
    save(pd.DataFrame(rows), "stopping", args.output)

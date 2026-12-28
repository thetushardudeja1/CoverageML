"""Prediction accuracy for 100 random divisions of the configurations and workloads into five folds (Table III).

The groups are sorted by their number of runs, with groups of equal size in random order, and each one is assigned to
the fold with the fewest runs so far.
"""
from common import options, run, save

import numpy as np
import pandas as pd

from prediction import accuracy, load

DATA = load()
RUNS = {"failure": DATA.finished, "ipc": DATA.has_ipc, "coverage": DATA.passed}


def divide(groups, runs, rng):
    """Fold of every run."""
    names, member = np.unique(groups, return_inverse=True)
    size = np.bincount(member, weights=runs, minlength=len(names))
    load_of_fold, fold = np.zeros(5), np.zeros(len(names), int)
    for group in np.lexsort((rng.random(len(names)), -size)):
        fold[group] = np.argmin(load_of_fold)
        load_of_fold[fold[group]] += size[group]
    return fold[member]


def one_division(seed):
    rng = np.random.default_rng(seed)
    rows = []
    for name, groups, x in (("configurations", DATA.configuration, DATA.known), ("workloads", DATA.workload, DATA.unknown)):
        fold = {task: divide(groups, runs, rng) for task, runs in RUNS.items()}
        rows.append({"held_out": name, "seed": seed, **accuracy(DATA, x, fold, 1)})
    return rows


if __name__ == "__main__":
    args = options(__doc__).parse_args()
    result = pd.DataFrame([row for rows in run(one_division, [(seed,) for seed in range(args.splits)], args.jobs) for row in rows])
    save(result, "fold_divisions", args.output)
    table = result.drop(columns="seed").groupby("held_out").quantile([0, 0.1, 0.5, 0.9, 1])
    save(table.rename_axis(["held_out", "quantile"]).reset_index(), "fold_divisions_summary", args.output)

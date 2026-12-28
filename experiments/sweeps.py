"""Workload sweeps and configuration sweeps at equal simulation budget (Table XIII, Fig. 9b)."""
from common import options, save

import numpy as np
import pandas as pd

from coverageml.data import MEASURES, TIME_LIMIT, lines, read_runs

BUDGETS = (10, 30, 60, 120)
REPEATS = 30


def sweep(coverage, time, rows, rng, reachable):
    """Mean coverage (%) of random orders after each budget and after all tests."""
    result = []
    for _ in range(REPEATS):
        order = rng.permutation(rows)
        clock = np.cumsum(time[order])
        covered = np.maximum.accumulate(coverage[order], axis=0).sum(axis=1) / reachable * 100
        result.append([covered[clock <= b][-1] if (clock <= b).any() else 0 for b in BUDGETS] + [covered[-1]])
    return np.mean(result, axis=0)


def budget_table(measure):
    """Development kernels with default inputs."""
    table, coverage = read_runs(measure)
    keep = ((table.workload_set == "development") & (table.type == "Kernel") & (table.input_divisor == 1)).to_numpy()
    table, coverage = table[keep].reset_index(drop=True), coverage[keep]
    order = table.sort_values(["workload", "configuration"]).index
    table, coverage = table.loc[order].reset_index(drop=True), coverage[order]
    time = np.minimum(table.runtime_s.to_numpy(), TIME_LIMIT)
    coverage = coverage & ((table.outcome == "PASS") & (table.runtime_s <= TIME_LIMIT)).to_numpy()[:, None]
    reachable, rng = coverage.any(axis=0).sum(), np.random.default_rng(1)
    for kind, group in (("workload sweep", "configuration"), ("configuration sweep", "workload")):
        values = np.array([sweep(coverage, time, np.where(table[group] == name)[0], rng, reachable)
                           for name in sorted(set(table[group]))])
        yield {"coverage": measure, "sweep": kind, **{f"{b}_s": v for b, v in zip(BUDGETS, values.mean(axis=0))},
               "complete": values.mean(axis=0)[-1]}


def by_source_file(measure):
    """Coverage of each RTL file by complete sweeps over all development workloads."""
    table, coverage = read_runs(measure)
    keep = ((table.workload_set == "development") & (table.input_divisor == 1) & (table.outcome == "PASS")).to_numpy()
    table, coverage, files = table[keep], coverage[keep], lines().file.to_numpy()
    reachable = coverage.any(axis=0)
    for name in sorted(set(files)):
        part = coverage[:, (files == name) & reachable]
        if part.shape[1] == 0:
            continue

        def mean(group):
            return 100 * np.mean([part[(table[group] == g).to_numpy()].any(axis=0).mean()
                                  for g in sorted(set(table[group]))])

        yield {"coverage": measure, "file": name, "lines": part.shape[1], "one_run": 100 * part.mean(),
               "workload_sweep": mean("configuration"), "configuration_sweep": mean("workload")}


if __name__ == "__main__":
    args = options(__doc__).parse_args()
    save(pd.DataFrame([row for m in MEASURES for row in budget_table(m)]), "sweeps", args.output)
    save(pd.DataFrame([row for m in MEASURES for row in by_source_file(m)]), "sweeps_by_file", args.output)

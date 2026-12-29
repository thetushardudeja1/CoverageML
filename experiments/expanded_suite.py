"""Coverage closure with the programs that the main evaluation of Nyuzi and Ibex leaves out (Section VI-I).

usage: python experiments/expanded_suite.py --design nyuzi|ibex
The expanded suites have 135 Nyuzi and 198 Ibex programs. The splits, seeds, targets, methods and constants are those of
closure.py. The programs and the reasons for leaving them out are listed in data/<design>/excluded_programs.csv.
"""
import os

os.environ["COVERAGEML_SUITE"] = "expanded"        # before the data are loaded; inherited by the worker processes

from common import by_measure, compare, options, run, save, split_tasks

import pandas as pd

from closure import TARGETS, one_split
from coverageml.data import load

if __name__ == "__main__":
    args = options(__doc__).parse_args()
    tasks = split_tasks(args.splits, "evaluation", "none")
    groups = by_measure(tasks, run(one_split, tasks, args.jobs))
    programs = {m: len(set(load(m)[1].workload)) for m in groups}
    save(pd.DataFrame([{"coverage": m, "programs": programs[m], **row} for m, costs in groups.items()
                       for row in compare(costs)]), "expanded_suite", args.output)
    rows = [{"coverage": m, "split": i, "target": t, "method": k, "tests": v[j, 0], "time_s": v[j, 1]}
            for m, costs in groups.items() for i, c in enumerate(costs) for k, v in c.items() for j, t in enumerate(TARGETS)]
    pd.DataFrame(rows).round(4).to_csv(args.output / "expanded_suite_splits.csv", index=False, lineterminator="\n")

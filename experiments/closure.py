"""Tests and simulation time to coverage closure, with isolation forest variants (Tables IV and VIII, Fig. 5a-c)."""
from common import MAIN, by_measure, compare, options, run, save, seed_of, split_tasks

import numpy as np
import pandas as pd

from coverageml import Parameters
from coverageml.baselines import isolation_forest, oracle_order
from coverageml.evaluation import (TARGETS, RecordedSimulator, baseline_costs, cost_of_order, cost_of_steps,
                                   coverageml_cost, make_split, needed, predict)

TIME_USE = {"as proposed": dict(alpha=0.0, early_stop=False),
            "early stopping": dict(alpha=0.0, early_stop=True),
            "runtime, alpha=0.35": dict(alpha=0.35, early_stop=True),
            "runtime, alpha=1": dict(alpha=1.0, early_stop=True)}


def forest_variants(everything):
    """The paper reports the iterative forest on predicted coverage, the best of its kind on the development set."""
    for name, use in TIME_USE.items():
        for features in ("coverage", "settings") if everything else ("coverage",):
            for iterative in (True, False) if everything else (True,):
                kind = "" if (features, iterative) == ("coverage", True) else \
                    f" [{features}, {'iterative' if iterative else 'single ranking'}]"
                yield f"Isolation forest, {name}{kind}", features, dict(use, iterative=iterative)


def one_split(measure, split, workload_set, forests):
    s = make_split(measure, seed_of(split), workload_set)
    costs = baseline_costs(s)
    prediction = predict(s)
    costs[MAIN] = coverageml_cost(s, Parameters(), split, prediction=prediction)
    costs["CoverageML (alpha=0)"] = coverageml_cost(s, Parameters(alpha=0.0), split, prediction=prediction)
    costs["Time oracle"] = np.array([
        cost_of_order(s.candidates, oracle_order(s.candidates, s.goal, needed(s.goal, t)), s.goal, (t,))[0]
        for t in TARGETS])

    names = np.array(sorted(set(s.candidates.workload)))
    features = {"coverage": prediction[0],
                "settings": np.column_stack([s.candidates.features, s.candidates.workload[:, None] == names])}
    for name, kind, use in forest_variants(forests == "all") if forests != "none" else ():
        steps = isolation_forest(features[kind], prediction[1], RecordedSimulator(s.candidates), split, **use)
        costs[name] = cost_of_steps(steps, s.goal)
    return costs


if __name__ == "__main__":
    parser = options(__doc__)
    parser.add_argument("--workloads", default="evaluation", choices=["evaluation", "development"])
    parser.add_argument("--forests", default="paper", choices=["none", "paper", "all"],
                        help="isolation forest variants: none (fast), the 4 in the paper, or all 16")
    args = parser.parse_args()
    tasks = split_tasks(args.splits, args.workloads, args.forests)
    groups = by_measure(tasks, run(one_split, tasks, args.jobs))
    name = "closure" if args.workloads == "evaluation" else f"closure_{args.workloads}"

    save(pd.DataFrame([{"coverage": m, **row} for m, costs in groups.items() for row in compare(costs)]),
         name, args.output)
    # improvement of CoverageML over every other method, computed within each split
    rows = []
    for measure, costs in groups.items():
        main = np.array([c[MAIN][1] for c in costs])
        for method in costs[0]:
            ratio = np.array([c[method][1] for c in costs]) / main
            rows.append({"coverage": measure, "compared_with": method, "fewer_tests": np.median(ratio[:, 0]),
                         "speedup": np.median(ratio[:, 1]), "fewer_tests_in_splits": np.mean(ratio[:, 0] > 1),
                         "faster_in_splits": np.mean(ratio[:, 1] > 1)})
    save(pd.DataFrame(rows), f"{name}_improvement", args.output)
    # individual splits, for box plots
    rows = [{"coverage": m, "split": i, "target": t, "method": k, "tests": v[j, 0], "time_s": v[j, 1]}
            for m, costs in groups.items() for i, c in enumerate(costs) for k, v in c.items() for j, t in enumerate(TARGETS)]
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(args.output / f"{name}_splits.csv", index=False, lineterminator="\n")

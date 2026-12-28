"""Nyuzi and Ibex: dataset characteristics, coverage at fixed time budgets, and baselines that know the test outcomes.

usage: python experiments/further_designs.py --design nyuzi|ibex
Every split also checks that no prediction and no first selection depends on results of tests not simulated yet.
"""
from common import MAIN, by_measure, options, random_generator, run, save, seed_of, split_tasks

from dataclasses import replace

import numpy as np
import pandas as pd

from coverageml import Parameters
from coverageml.baselines import random_order, round_robin_order
from coverageml.data import line_presence, load
from coverageml.evaluation import RecordedSimulator, coverageml_cost, coverageml_steps, make_split, median_cost, predict
from coverageml.selection import select

BUDGETS = (5, 10, 30, 60, 120)        # seconds, fixed before the results were computed
ALPHAS = {MAIN: 0.35, "CoverageML (alpha=0)": 0.0}


def at_budgets(clock, covered, total):
    """Share of the reachable lines covered by tests that finished within each budget."""
    return [covered[k - 1] / total if (k := np.searchsorted(clock, b, side="right")) else 0.0 for b in BUDGETS]


def budgets_of_split(measure, split):
    s = make_split(measure, seed_of(split))
    prediction, total, rng = predict(s), s.goal.sum(), random_generator(split)
    budget = {}
    for name, alpha in ALPHAS.items():
        seen, clock, covered = np.zeros(len(s.goal), bool), [], []
        for step in coverageml_steps(s, Parameters(alpha=alpha), split, prediction):
            seen = seen | step.coverage
            clock.append(step.clock); covered.append((seen & s.goal).sum())
            if step.clock > BUDGETS[-1]:
                break
        budget[name] = at_budgets(clock, covered, total)
    for name, order in (("Random", random_order), ("Round-robin", round_robin_order)):
        values = []
        for _ in range(40):
            o = order(s.candidates, rng)
            hit = np.maximum.accumulate(s.candidates.coverage[o], axis=0)[:, s.goal].sum(axis=1)
            values.append(at_budgets(np.cumsum(s.candidates.time[o]), hit, total))
        budget[name] = np.median(values, axis=0)

    # leakage checks
    assert not set(s.training.configuration) & set(s.unseen)
    noise = np.random.default_rng(split)
    fake = replace(s.candidates, time=noise.uniform(1, 50, len(s.candidates)),
                   coverage=noise.random(s.candidates.coverage.shape) < .5, passed=noise.random(len(s.candidates)) < .5)
    changed = replace(s, candidates=fake)
    again = predict(changed)
    assert all((a == b).all() for a, b in zip(prediction, again)), "a prediction depends on hidden results"
    simulator, other = RecordedSimulator(s.candidates), RecordedSimulator(fake)
    next(select(*prediction, simulator, Parameters(), split)); next(select(*again, other, Parameters(), split))
    assert simulator.requested == other.requested, "the first selection depends on hidden results"
    return budget


def characteristics():
    rows = []
    for measure in ("total", "post_reset"):
        runs, tests = load(measure)
        presence = np.array(list(line_presence().values()))
        reach, size = [], []
        overlap = []
        for c in sorted(set(tests.configuration)):
            own = tests.coverage[(tests.configuration == c) & tests.passed]
            goal = own.any(axis=0).sum()
            size.append(goal); reach.append(own.sum(axis=1) / goal)
            inter = own.astype(float) @ own.T.astype(float); n = own.sum(axis=1)
            j = inter / (n[:, None] + n[None] - inter); overlap.append(j[np.triu_indices(len(n), 1)].mean())
        reach = np.concatenate(reach)
        rows.append(dict(coverage=measure, tests=len(tests), workloads=len(set(tests.workload)),
                         configurations=len(set(tests.configuration)), pass_rate=tests.passed.mean(),
                         lines=tests.coverage.shape[1], lines_reached=tests.coverage.any(axis=0).sum(),
                         lines_built_min=presence.sum(1).min(), lines_built_max=presence.sum(1).max(),
                         time_p10=np.percentile(tests.time, 10), time_median=np.median(tests.time),
                         time_p90=np.percentile(tests.time, 90), time_max=tests.time.max(), time_total=tests.time.sum(),
                         share_time_top10=np.sort(tests.time)[::-1][:len(tests) // 10].sum() / tests.time.sum(),
                         one_test_covers_median=np.median(reach), one_test_covers_max=reach.max(),
                         mean_overlap=np.mean(overlap), distinct_vectors=len(np.unique(tests.coverage[tests.passed], axis=0))
                         / tests.passed.sum()))
    return pd.DataFrame(rows).set_index("coverage").T.rename_axis("property").reset_index()


def known_outcomes(measure, split):
    """Methods that know in advance which tests pass. The CoverageML row without this knowledge has to find out."""
    s, rng = make_split(measure, seed_of(split)), random_generator(split)
    supported = s.candidates.take(s.candidates.passed)
    informed = replace(s, candidates=supported)
    return {f"{MAIN}, supported tests only": coverageml_cost(informed, Parameters(), split),
            "CoverageML (alpha=0), supported tests only": coverageml_cost(informed, Parameters(alpha=0.0), split),
            MAIN: coverageml_cost(s, Parameters(), split),
            "Random, supported tests only": median_cost(random_order, supported, s.goal, rng),
            "Round-robin, supported tests only": median_cost(round_robin_order, supported, s.goal, rng)}


def known_outcomes_table(groups):
    rows = []
    for measure, costs in groups.items():
        for i, target in enumerate((0.95, 0.99)):
            for reference, label in ((MAIN, "all tests"), (f"{MAIN}, supported tests only", "supported tests only")):
                main = np.array([c[reference][i] for c in costs])
                for method in costs[0]:
                    cost = np.array([c[method][i] for c in costs])
                    ratio = cost / main
                    rows.append({"reference": label, "coverage": measure, "target": target, "method": method,
                                 "tests": np.median(cost[:, 0]), "time_s": np.median(cost[:, 1]),
                                 "fewer_tests": np.median(ratio[:, 0]), "speedup": np.median(ratio[:, 1]),
                                 "faster_in_splits": np.mean(ratio[:, 1] > 1)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    args = options(__doc__).parse_args()
    save(characteristics(), "characteristics", args.output)
    tasks = split_tasks(args.splits)
    groups = by_measure(tasks, run(budgets_of_split, tasks, args.jobs))
    save(pd.DataFrame([{"coverage": m, "method": k,
                        **{f"{b}s": np.median([r[k][i] for r in results]) for i, b in enumerate(BUDGETS)}}
                       for m, results in groups.items() for k in results[0]]), "budgets", args.output, 6)
    save(known_outcomes_table(by_measure(tasks, run(known_outcomes, tasks, args.jobs))), "known_outcomes", args.output)

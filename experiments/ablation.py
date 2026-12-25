"""Ablation, runtime exponent and early-stop factor (Table VIII, Section VI-D) and accuracy of the line-hit and runtime models."""
from common import RANDOM, by_measure, compare, options, run, save, seed_of, split_tasks

from dataclasses import replace

import numpy as np
import pandas as pd

from coverageml import Parameters
from coverageml.baselines import random_order
from coverageml.data import line_presence, load
from coverageml.evaluation import (RecordedSimulator, cost_of_steps, coverageml_cost, make_split, median_cost,
                                   predict)
from coverageml.selection import Step

BASE = Parameters()
VARIANTS = {
    "Complete method": BASE,
    "No configuration factor": replace(BASE, use_configuration_model=False),
    "No structural prior": replace(BASE, use_prior=False),
    "No hardware similarity": replace(BASE, kernel_width=1e3),
    "No runtime model": replace(BASE, use_runtime=False),
    "No early stopping": replace(BASE, limit_factor=0),
    "No coverage feedback": BASE,
    **{f"alpha={a:g}": replace(BASE, alpha=a) for a in (0, 0.1, 0.2, 0.35, 0.5, 0.75, 1)},
    **{f"early-stop factor {c:g}": replace(BASE, limit_factor=c) for c in (1.5, 2, 3, 5, 10)},
}
BINS = np.arange(0, 1, 0.1)       # ten equal intervals of the predicted probability


def fixed_ranking(probability, runtime, simulator, p):
    """Rank once by the initial score. Observed coverage is not used; stopped tests are repeated at the end."""
    order = np.argsort(-(probability.sum(axis=1) + 1e-3) / runtime ** p.alpha, kind="stable")
    clock, stopped = 0.0, []
    for test in order:
        finished, coverage, time = simulator.run(test, max(p.limit_minimum, p.limit_factor * runtime[test]))
        clock += time
        if not finished:
            stopped.append(test)
        yield Step(test, finished, coverage, time, clock, np.nan)
    for test in stopped:
        finished, coverage, time = simulator.run(test)
        clock += time
        yield Step(test, finished, coverage, time, clock, np.nan)


def forest_probability(split):
    """Replace the line-hit model by one random forest over all lines. The prior is kept."""
    from sklearn.ensemble import RandomForestRegressor
    names = np.array(sorted(set(split.training.workload) | set(split.candidates.workload)))

    def features(tests):
        return np.column_stack([tests.features, tests.log_size, tests.workload[:, None] == names])

    forest = RandomForestRegressor(200, max_features=0.5, random_state=0, n_jobs=1)
    forest.fit(features(split.training), split.training.coverage.astype(np.float32))
    probability = np.clip(forest.predict(features(split.candidates)), 0, 0.999)
    presence = line_presence()
    known = np.any([presence[c] for c in set(split.training.configuration)], axis=0)
    new = np.array([presence[c] & ~known for c in split.candidates.configuration])
    return np.maximum(probability, BASE.prior * new)


def accuracy(probability, truth):
    from sklearn.metrics import roc_auc_score
    probability, truth = probability.ravel(), truth.ravel()
    index = np.searchsorted(BINS, probability, side="right") - 1
    bins = [np.bincount(index, w, len(BINS)) for w in (np.ones(len(truth)), probability, truth.astype(float))]
    return dict(auc=roc_auc_score(truth, probability), brier=np.mean((probability - truth) ** 2), bins=np.array(bins))


def one_split(measure, split):
    s = make_split(measure, seed_of(split))
    costs = {RANDOM: median_cost(random_order, s.default, s.goal, s.rng)}
    for name, p in VARIANTS.items():
        prediction = predict(s, p)
        if name == "No coverage feedback":
            steps = fixed_ranking(*prediction, RecordedSimulator(s.candidates), p)
            costs[name] = cost_of_steps(steps, s.goal)
        else:
            costs[name] = coverageml_cost(s, p, split, prediction=prediction)
    probability, runtime = predict(s)
    forest = forest_probability(s)
    costs["Random forest line model"] = coverageml_cost(s, BASE, split, prediction=(forest, runtime))

    reachable = load(measure)[0].coverage.any(axis=0)       # lines hit in at least one run
    truth = s.candidates.coverage[:, reachable]
    models = {"CoverageML": accuracy(probability[:, reachable], truth),
              "Random forest": accuracy(forest[:, reachable], truth)}
    factor = np.maximum(runtime / s.candidates.time, s.candidates.time / runtime)
    return costs, models, factor


if __name__ == "__main__":
    args = options(__doc__).parse_args()
    tasks = split_tasks(args.splits)
    groups = by_measure(tasks, run(one_split, tasks, args.jobs))
    save(pd.DataFrame([{"coverage": m, **row} for m, r in groups.items() for row in compare([x[0] for x in r])]),
         "ablation", args.output)
    quality, reliability = [], []
    for measure, results in groups.items():
        factor = np.concatenate([r[2] for r in results])
        for model in ("CoverageML", "Random forest"):
            count, predicted, observed = np.sum([r[1][model]["bins"] for r in results], axis=0)
            used = count > 0
            count, predicted, observed = count[used], predicted[used] / count[used], observed[used] / count[used]
            gap = np.abs(predicted - observed)
            quality.append({"coverage": measure, "line_model": model,
                            "auc": np.median([r[1][model]["auc"] for r in results]),
                            "brier": np.median([r[1][model]["brier"] for r in results]),
                            "mean_deviation": np.average(gap, weights=count),
                            "share_within_0.1": count[gap <= 0.1].sum() / count.sum(),
                            "median_runtime_error_factor": np.median(factor)})
            reliability += [{"coverage": measure, "line_model": model, "predicted": a, "observed": b, "share": c}
                            for a, b, c in zip(predicted, observed, count / count.sum())]
    save(pd.DataFrame(quality), "model_accuracy", args.output)
    save(pd.DataFrame(reliability), "reliability", args.output)

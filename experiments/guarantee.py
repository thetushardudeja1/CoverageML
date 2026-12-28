"""Upper bound on the best possible expected coverage, computed from the predictions of each split (Section IV-E, Table XI).

For a monotone submodular F and any set S, no k tests exceed F(S) plus the k largest marginal gains at S, and no
tests with total predicted time B exceed F(S) plus the fractional knapsack value of these gains. The smallest
value over all prefixes S of the selection is an upper bound on the optimum. The rule is the idealized one, i.e.,
without the factor 0.9, early stopping and feedback.
"""
from common import by_measure, options, run, save, seed_of, split_tasks

import numpy as np
import pandas as pd

from coverageml.evaluation import make_split, predict

ALPHAS = (0.0, 0.35, 1.0)


def knapsack(gain, time, budgets):
    """Fractional knapsack value for every budget: linear between the tests in order of gain per second."""
    order = np.argsort(-gain / time)
    return np.interp(budgets, np.append(0, np.cumsum(time[order])), np.append(0, np.cumsum(gain[order])))


def one_split(measure, split):
    probability, time = predict(make_split(measure, seed_of(split)))
    ratio = time.max() / time.min()
    result = {}
    for alpha in ALPHAS:
        open_, waiting = np.ones(probability.shape[1]), np.ones(len(time), bool)
        value, spent, gains = [0.0], [0.0], []
        while waiting.any():
            gain = np.where(waiting, probability @ open_, 0)
            gains.append(gain)
            test = int(np.where(waiting, gain / time ** alpha, -1).argmax())
            value.append(value[-1] + gain[test]); spent.append(spent[-1] + time[test])
            open_ *= 1 - probability[test]
            waiting[test] = False
        value, spent = np.array(value), np.array(spent)
        best_count, best_time = np.full(len(time), np.inf), np.full(len(time), np.inf)
        for j, gain in enumerate(gains):
            best_count = np.minimum(best_count, value[j] + np.cumsum(np.sort(gain)[::-1]))
            best_time = np.minimum(best_time, value[j] + knapsack(gain, time, spent[1:]))
        count, seconds = value[1:] / best_count, value[1:] / best_time
        result[alpha] = dict(runtime_ratio=ratio, worst_case_tests=1 - np.exp(-ratio ** -alpha),
                             worst_case_time=1 - np.exp(-ratio ** -(1 - alpha)),
                             tests_first=count[0], tests_min=min(count), tests_at_5=count[4], tests_at_10=count[9],
                             time_first=seconds[0], time_min=min(seconds), time_at_5=seconds[4], time_at_10=seconds[9])
    return result


if __name__ == "__main__":
    args = options(__doc__).parse_args()
    tasks = split_tasks(args.splits)
    rows = []
    for measure, results in by_measure(tasks, run(one_split, tasks, args.jobs)).items():
        for alpha in ALPHAS:
            table = pd.DataFrame([r[alpha] for r in results])
            for name, value in (("median", table.median()), ("minimum", table.min())):
                rows.append({"coverage": measure, "alpha": alpha, "over_splits": name, **value})
    save(pd.DataFrame(rows), "guarantee", args.output)

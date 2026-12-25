"""Selection order in one split, step by step (Fig. 7).

The example is the split whose gains in tests and time are both closest to the
medians over all splits (sum of the absolute logarithmic distances).
"""
from common import options, run, save, seed_of

import numpy as np
import pandas as pd

from coverageml.baselines import random_order
from coverageml.evaluation import coverageml_cost, coverageml_steps, make_split, median_cost, needed, predict

MEASURE = "post_reset"


def gains(split):
    s = make_split(MEASURE, seed_of(split))
    return median_cost(random_order, s.default, s.goal, s.rng)[1] / coverageml_cost(s, seed=split)[1]


if __name__ == "__main__":
    args = options(__doc__).parse_args()
    distance = np.log(run(gains, [(i,) for i in range(args.splits)], args.jobs))
    split = int(np.abs(distance - np.median(distance, axis=0)).sum(axis=1).argmin())
    s = make_split(MEASURE, seed_of(split))
    prediction = predict(s)
    covered, rows = np.zeros(len(s.goal), bool), []
    for step in coverageml_steps(s, seed=split, prediction=prediction):
        new = (step.coverage & s.goal & ~covered).sum()
        covered |= step.coverage
        rows.append({"split": split, "workload": s.candidates.workload[step.test],
                     "configuration": s.candidates.configuration[step.test], "expected_new_lines": step.expected_gain,
                     "new_lines": new, "predicted_s": prediction[1][step.test], "time_s": step.time,
                     "total_s": step.clock, "finished": step.finished,
                     "coverage_percent": 100 * (covered & s.goal).sum() / s.goal.sum()})
        if (covered & s.goal).sum() >= needed(s.goal, 0.99):
            break
    save(pd.DataFrame(rows), "worked_example", args.output)

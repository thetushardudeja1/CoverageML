"""Selection without any earlier RTL coverage (Section IV-G).

The ranking uses only what is known before the first simulation: the instruction
types in the kernel binary and the RTL lines present in each build. A small
runtime model and the pass rate of each workload are updated after every test.
"""
import numpy as np
import pandas as pd

from .data import DATA, START_UP, TIME_LIMIT
from .selection import Step

WEIGHTS = dict(instruction=1.0, new_line=0.03, unfinished=5.0, distance=0.5)


def instruction_types():
    """Return {workload: vector of instruction types that occur in its kernel binary}."""
    table = pd.read_csv(DATA / "kernel_instruction_types.csv")
    kinds = sorted(set(table[["opcode", "funct3", "funct7", "rs2"]].itertuples(index=False, name=None)))
    column = {kind: i for i, kind in enumerate(kinds)}
    result = {}
    for workload, rows in table.groupby("workload"):
        result[workload] = np.zeros(len(kinds), bool)
        for kind in rows[["opcode", "funct3", "funct7", "rs2"]].itertuples(index=False, name=None):
            result[workload][column[kind]] = True
    return result


def select_without_training(candidates, presence, instructions, simulator, seed=0, weights=WEIGHTS):
    n = len(candidates)
    present = np.array([presence[c] for c in candidates.configuration])
    types = np.array([instructions[w] for w in candidates.workload])
    same = candidates.workload[:, None] == candidates.workload[None]
    distance = ((candidates.features[:, None] - candidates.features[None]) ** 2).sum(axis=2)
    similarity = np.exp(-distance / 2)

    # Bayesian linear model of ln(t - t_0) with a prior slope of 0.6 for the hardware size
    inputs = np.column_stack([np.ones(n), candidates.log_size - candidates.log_size.mean()])
    prior, precision = np.array([0.0, 0.6]), np.diag([0.3, 4.0])

    types_seen, lines_seen = np.zeros(types.shape[1], bool), np.zeros(present.shape[1], bool)
    waiting, stopped = np.ones(n, bool), np.zeros(n, bool)
    passes, failures, nearest = np.zeros(n), np.zeros(n), np.zeros(n)
    tie = rng_tie(seed, n)
    done, log_time, clock = [], [], 0.0
    while waiting.any():
        # first factor of Eq. (14)
        novelty = (weights["instruction"] * types[:, ~types_seen].sum(axis=1)
                   + weights["new_line"] * (present & ~lines_seen).sum(axis=1) * bool(done)
                   + weights["unfinished"] * (passes == 0)
                   + weights["distance"] * (1 - nearest) + 0.02)
        estimate = inputs @ prior
        if done:
            x, y = inputs[done], np.array(log_time)
            coefficients = prior + np.linalg.solve(x.T @ x / 0.5 + precision, x.T @ (y - x @ prior) / 0.5)
            near = (similarity[:, done] + 0.1) * same[:, done]
            estimate = inputs @ coefficients + near @ (y - x @ coefficients) / (near.sum(axis=1) + 0.3)
        runtime = np.minimum(START_UP + np.exp(np.clip(estimate, -6, 6)), TIME_LIMIT)

        score = novelty * (passes + 2) / (passes + failures + 2) * tie         # Eq. (14)
        score = np.where(stopped, score * 1e-3, score)
        score[~waiting] = -1
        test = int(score.argmax())
        limit = max(2.0, 3 * runtime[test]) if len(done) >= 5 and not stopped[test] else np.inf
        finished, coverage, time = simulator.run(test, limit)
        clock += time
        if not finished:
            stopped[test] = True
        else:
            waiting[test] = False
            if coverage.any():
                done.append(test)
                log_time.append(np.log(max(time - START_UP, 0.02)))
                types_seen |= types[test]
                lines_seen |= present[test]
                passes += same[:, test]
                nearest = np.maximum(nearest, similarity[:, test] * same[:, test])
            else:
                failures += same[:, test]
        yield Step(test, finished, coverage, time, clock, np.nan)


def rng_tie(seed, n):
    return 1 + np.random.default_rng(seed).random(n) * 1e-3

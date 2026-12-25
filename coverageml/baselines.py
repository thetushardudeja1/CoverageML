"""Reference methods. Each order function returns the sequence in which tests are simulated."""
import numpy as np

from .model import Parameters
from .selection import Step


def random_order(tests, rng):
    return rng.permutation(len(tests))


def round_robin_order(tests, rng):
    """Every workload once per round, on randomly chosen configurations."""
    remaining = {name: list(rng.permutation(np.where(tests.workload == name)[0]))
                 for name in rng.permutation(sorted(set(tests.workload)))}
    order = []
    while any(remaining.values()):
        for candidates in remaining.values():
            if candidates:
                order.append(candidates.pop())
    return np.array(order)


def smallest_first_order(tests, rng):
    """Configurations with the fewest hardware threads first."""
    return np.lexsort((rng.random(len(tests)), tests.log_size))


def oracle_order(tests, goal, target):
    """Greedy reference that knows the true coverage and runtime of every test."""
    covers, time = tests.coverage & goal, tests.time
    best = None
    for alpha in (0, 0.1, 0.25, 0.5, 0.75, 1):
        chosen, covered, waiting = [], np.zeros(len(goal), bool), np.ones(len(tests), bool)
        while covered.sum() < target and waiting.any():
            gain = (covers & ~covered).sum(axis=1).astype(float)
            score = np.minimum(gain, target - covered.sum()) / time ** alpha
            score[~waiting] = -1
            test = int(score.argmax())
            if gain[test] == 0:
                break
            chosen.append(test)
            waiting[test] = False
            covered |= covers[test]
        for test in sorted(chosen, key=lambda i: -time[i]):      # drop tests that became redundant
            rest = [i for i in chosen if i != test]
            if rest and covers[rest].any(axis=0).sum() >= target:
                chosen = rest
        candidate = (time[chosen].sum(), len(chosen), chosen)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    return np.array(best[2])


def isolation_forest(features, runtime, simulator, seed=0, alpha=0.0, early_stop=False,
                     iterative=True, warm_up=5, p=Parameters()):
    """Test selection with an isolation forest, after Liang et al. (DAC 2023).

    The most unusual test is simulated next. In the iterative version the forest
    is fitted again on the simulated tests after `warm_up` random tests.
    """
    from sklearn.ensemble import IsolationForest

    def anomaly(rows, random_state):
        forest = IsolationForest(n_estimators=100, random_state=random_state, n_jobs=1)
        return -forest.fit(features[rows]).score_samples(features)

    features = features[:, features.std(axis=0) > 1e-9]
    n = len(features)
    rng = np.random.default_rng(seed)
    tie = rng.random(n) * 1e-9
    waiting, stopped = np.ones(n, bool), np.zeros(n, bool)
    first = rng.permutation(n)[:warm_up]
    score = None if iterative else anomaly(np.arange(n), seed)
    seen, fitted, step, clock = set(), 0, 0, 0.0
    while waiting.any():
        if iterative and step < warm_up:
            test = int(first[step])
        else:
            if iterative and len(seen) != fitted:
                score, fitted = anomaly(sorted(seen), seed + step), len(seen)
            value = score / runtime ** alpha + tie
            value = np.where(stopped, value * 1e-3, value)
            value[~waiting] = -1
            test = int(value.argmax())
        step += 1
        seen.add(test)
        limit = np.inf
        if early_stop and not stopped[test]:
            limit = max(p.limit_minimum, p.limit_factor * runtime[test])
        finished, coverage, time = simulator.run(test, limit)
        clock += time
        if finished:
            waiting[test] = False
        else:
            stopped[test] = True
        yield Step(test, finished, coverage, time, clock, np.nan)

"""Coverage-guided selection (Algorithm 1).

The selection never receives the recorded coverage or runtime. It has to ask a
simulator, which reveals the result of a test only after the test was selected.
"""
from dataclasses import dataclass

import numpy as np

from .model import Parameters


@dataclass
class Step:
    """State after one selected test."""
    test: int                 # index of the candidate
    finished: bool            # False if the test was stopped at its time limit
    coverage: np.ndarray      # lines covered by this test (none if stopped or failed)
    time: float               # simulation time of this step in seconds
    clock: float              # accumulated time, including any wait for a build
    expected_gain: float      # expected number of new lines before the test


class RecordedSimulator:
    """Replays recorded simulations and reveals each result only on request."""

    def __init__(self, tests):
        self._tests = tests
        self.requested = []

    def run(self, test, limit=np.inf):
        """Return (finished, coverage, time). A stopped test reveals only that it was too slow."""
        self.requested.append(test)
        nothing = np.zeros(self._tests.coverage.shape[1], bool)
        if self._tests.time[test] > limit:
            return False, nothing, limit
        return True, self._tests.coverage[test] if self._tests.passed[test] else nothing, self._tests.time[test]


def select(probability, runtime, simulator, p=Parameters(), seed=0, minimum_gain=None, ready=None):
    """Select tests one at a time and yield a Step after each simulation.

    probability:  predicted line-hit probabilities, candidates x lines
    runtime:      predicted runtimes in seconds
    minimum_gain: end when no candidate is expected to add this many new lines
    ready:        time at which the build of each candidate is available
    """
    n, lines = probability.shape
    if not p.use_runtime:
        runtime = np.ones(n)
    limited = p.use_runtime and p.limit_factor > 0
    weight = np.ones(lines)                             # m in Eq. (7)
    waiting = np.ones(n, bool)
    stopped = np.zeros(n, bool)
    tie = np.random.default_rng(seed).random(n) * 1e-7  # random order among equal scores
    clock = 0.0
    while waiting.any():
        if ready is not None and not (waiting & (ready <= clock)).any():
            clock = ready[waiting].min()
        gain = probability @ weight                     # Eq. (7)
        if minimum_gain is not None and gain[waiting].max() < minimum_gain:
            return
        score = (gain + 1e-3) / runtime ** p.alpha + tie          # Eq. (8); 1e-3 orders tests by time
        score = np.where(stopped, score * 1e-3, score)            # when no gain is left
        score[~waiting] = -1
        if ready is not None:
            score[ready > clock] = -1
        test = int(score.argmax())

        limit = np.inf
        if limited and not stopped[test]:
            limit = max(p.limit_minimum, p.limit_factor * runtime[test])
        finished, coverage, time = simulator.run(test, limit)
        clock += time
        if finished:
            waiting[test] = False
            weight[coverage] = 0                                  # Eq. (9)
            weight[~coverage] *= 1 - p.miss_factor * probability[test][~coverage]
        else:
            stopped[test] = True
        yield Step(test, finished, coverage, time, clock, float(gain[test]))

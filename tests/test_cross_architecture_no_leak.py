"""Checks for all three designs that the selection uses no result of a test before that test was simulated.

Every design is loaded in its own process: python tests/test_cross_architecture_no_leak.py <check> runs one check for the
design in COVERAGEML_DESIGN.
"""
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pytest

SPLITS = [("total", 9000), ("post_reset", 9007)]
PREFIXES = (0, 1, 3, 7)        # number of simulated tests whose results stay unchanged


def change_coverage(tests, rows, rng):
    coverage = tests.coverage.copy()
    coverage[rows] = rng.random((len(rows), coverage.shape[1])) < 0.5
    return {"coverage": coverage}


def change_runtime(tests, rows, rng):
    time = tests.time.copy()
    time[rows] = rng.uniform(0.2, 60, len(rows))
    return {"time": time}


def change_outcome(tests, rows, rng):
    passed = tests.passed.copy()
    passed[rows] = ~passed[rows]
    return {"passed": passed}


def hidden_results(change):
    """Changed results of tests not simulated so far alter neither a prediction nor the next choice."""
    from coverageml import Parameters
    from coverageml.evaluation import RecordedSimulator, make_split, predict
    from coverageml.selection import select

    def choices(tests, prediction, alpha, count):
        simulator = RecordedSimulator(tests)
        steps = select(*prediction, simulator, Parameters(alpha=alpha), 3)
        for _ in range(count):
            next(steps)
        return simulator.requested

    for measure, seed in SPLITS:
        s = make_split(measure, seed)
        prediction = predict(s)
        for alpha in (0.35, 0.0):
            chosen = choices(s.candidates, prediction, alpha, max(PREFIXES) + 1)
            for count in PREFIXES:
                rows = np.setdiff1d(np.arange(len(s.candidates)), chosen[:count])
                changed = replace(s.candidates, **change(s.candidates, rows, np.random.default_rng(count)))
                again = predict(replace(s, candidates=changed))
                assert all(np.array_equal(a, b) for a, b in zip(prediction, again))
                assert choices(changed, again, alpha, count + 1) == chosen[:count + 1]


def disjoint_configurations():
    """The training tests and the candidates have no configuration in common, in all 100 splits."""
    from coverageml.evaluation import FIRST_SEED, make_split
    for measure in ("total", "post_reset"):
        for seed in range(FIRST_SEED, FIRST_SEED + 100):
            s = make_split(measure, seed)
            training, unseen = set(s.training.configuration), set(s.candidates.configuration)
            assert not training & unseen and len(training) == 12 and len(unseen) == 6
            assert set(s.default.configuration) == unseen


def target_is_unknown():
    """The lines that define the target do not influence the selection."""
    from coverageml.evaluation import coverageml_steps, make_split
    for measure, seed in SPLITS:
        s = make_split(measure, seed)
        first = [step.test for _, step in zip(range(10), coverageml_steps(s, seed=1))]
        for goal in (np.zeros_like(s.goal), ~s.goal):
            other = replace(s, goal=goal)
            assert first == [step.test for _, step in zip(range(10), coverageml_steps(other, seed=1))]


def interrupted_tests():
    """An interrupted test costs its limit and reveals no coverage. Its repetition is charged in full.

    Tests rarely exceed the limit of the paper on Nyuzi and Ibex, so a limit below the predicted runtime is also checked.
    """
    from coverageml.evaluation import coverageml_steps, make_split, predict
    from coverageml.model import Parameters
    for p in (Parameters(), Parameters(limit_factor=0.9, limit_minimum=0.0)):
        found = 0
        for measure, seed in SPLITS:
            s = make_split(measure, seed)
            runtime = predict(s)[1]
            clock, interrupted, finished = 0.0, set(), set()
            for step in coverageml_steps(s, p, seed=1):
                clock += step.time
                assert np.isclose(clock, step.clock)
                limit = max(p.limit_minimum, p.limit_factor * runtime[step.test])
                if step.finished:
                    assert step.time == s.candidates.time[step.test] and step.test not in finished
                    assert step.test in interrupted or step.time <= limit
                    finished.add(step.test)
                else:
                    assert step.time == limit < s.candidates.time[step.test] and not step.coverage.any()
                    assert step.test not in interrupted
                    interrupted.add(step.test)
            assert finished == set(range(len(s.candidates)))
            found += len(interrupted)
    assert found, "no test was interrupted with the tight limit, so nothing was checked"


def structural_presence():
    """No simulation covers a line that its configuration does not contain, and the lines are those of the dataset."""
    from coverageml.data import MEASURES, configurations, line_presence, lines, read_runs
    assert set(line_presence()) == set(configurations().index) and len(configurations()) == 18
    for measure in MEASURES:
        table, coverage = read_runs(measure)
        presence = np.array([line_presence()[c] for c in table.configuration])
        assert coverage.shape == presence.shape and coverage.shape[1] == len(lines())
        assert not (coverage & ~presence).any()


CHECKS = {"hidden_coverage": lambda: hidden_results(change_coverage),
          "hidden_runtime": lambda: hidden_results(change_runtime),
          "hidden_outcome": lambda: hidden_results(change_outcome),
          "disjoint_configurations": disjoint_configurations,
          "target_is_unknown": target_is_unknown,
          "interrupted_tests": interrupted_tests,
          "structural_presence": structural_presence}


@pytest.mark.parametrize("check", CHECKS)
@pytest.mark.parametrize("design", ["vortex", "nyuzi", "ibex"])
def test_design(design, check):
    result = subprocess.run([sys.executable, __file__, check], env={**os.environ, "COVERAGEML_DESIGN": design},
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


if __name__ == "__main__":
    CHECKS[sys.argv[1]]()

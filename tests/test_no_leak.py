"""The selection must not depend on results of tests that were not simulated yet."""
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from coverageml import Parameters
from coverageml.baselines import isolation_forest
from coverageml.data import Candidates, line_presence, load
from coverageml.evaluation import RecordedSimulator, coverageml_steps, make_split, needed, predict
from coverageml.no_training import instruction_types, select_without_training
from coverageml.selection import select

SPLITS = [("total", 9000), ("total", 9031), ("post_reset", 9007), ("post_reset", 9076)]


def scramble(tests, rng, keep=()):
    """Replace all results by random ones, except for the tests in keep."""
    change = np.setdiff1d(np.arange(len(tests)), list(keep))
    coverage, time, passed = tests.coverage.copy(), tests.time.copy(), tests.passed.copy()
    coverage[change] = rng.random((len(change), coverage.shape[1])) < 0.5
    time[change] = rng.uniform(0.3, 60, len(change))
    passed[change] = rng.random(len(change)) < 0.5
    coverage[~passed] = False
    return replace(tests, coverage=coverage, time=time, passed=passed)


@pytest.mark.parametrize("measure, seed", SPLITS)
def test_prediction_does_not_use_results_of_candidates(measure, seed):
    split = make_split(measure, seed)
    before = predict(split)
    split.candidates = scramble(split.candidates, np.random.default_rng(1))
    split.goal = ~split.goal
    after = predict(split)
    assert np.array_equal(before[0], after[0]) and np.array_equal(before[1], after[1])


def test_candidates_carry_no_results():
    split = make_split("total", 9000)
    known = split.candidates.without_results()
    assert type(known) is Candidates
    assert set(vars(known)) == {"workload", "configuration", "features", "log_size"}


def methods(split):
    probability, runtime = predict(split)
    yield "alpha=0.35", lambda simulator: select(probability, runtime, simulator, Parameters(), 3)
    yield "alpha=0", lambda simulator: select(probability, runtime, simulator, Parameters(alpha=0.0), 3)
    yield "isolation forest", lambda simulator: isolation_forest(probability, runtime, simulator, 3)


@pytest.mark.parametrize("measure, seed", SPLITS)
def test_choice_depends_only_on_finished_tests(measure, seed):
    """Changing every result that was not requested so far leaves the choices so far, and the next one, unchanged."""
    split = make_split(measure, seed)
    for name, start in methods(split):
        simulator = RecordedSimulator(split.candidates)
        steps = start(simulator)
        for _ in range(12):
            next(steps)
        chosen = list(simulator.requested)
        for count in (0, 1, 3, 7, 11):
            changed = RecordedSimulator(scramble(split.candidates, np.random.default_rng(count), chosen[:count]))
            steps = start(changed)
            for _ in range(count + 1):
                next(steps)
            assert changed.requested == chosen[:count + 1], name


def test_ranking_without_training_depends_only_on_finished_tests():
    _, tests = load("total")
    instructions = instruction_types()
    unseen = sorted(set(tests.configuration))[:6]
    tests = tests.take(np.isin(tests.workload, list(instructions)) & np.isin(tests.configuration, unseen))

    def start(simulator):
        return select_without_training(tests.without_results(), line_presence(), instructions, simulator, 3)

    simulator = RecordedSimulator(tests)
    steps = start(simulator)
    for _ in range(12):
        next(steps)
    chosen = list(simulator.requested)
    for count in (0, 1, 3, 7, 11):
        changed = RecordedSimulator(scramble(tests, np.random.default_rng(count), chosen[:count]))
        steps = start(changed)
        for _ in range(count + 1):
            next(steps)
        assert changed.requested == chosen[:count + 1]


def test_a_stopped_test_reveals_nothing_but_its_limit():
    split = make_split("total", 9000)
    slow = int(split.candidates.time.argmax())
    finished, coverage, time = RecordedSimulator(split.candidates).run(slow, limit=1.0)
    assert not finished and not coverage.any() and time == 1.0


def test_training_and_unseen_configurations_do_not_overlap():
    for measure, seed in SPLITS:
        split = make_split(measure, seed)
        training, unseen = set(split.training.configuration), set(split.candidates.configuration)
        assert not training & unseen and len(training) == 12 and len(unseen) == 6
        assert set(split.default.configuration) == unseen


def test_evaluation_and_development_workloads_do_not_overlap():
    evaluation, development = (set(load("total", s)[0].workload) for s in ("evaluation", "development"))
    assert len(evaluation) == 17 and len(development) == 32 and not evaluation & development


def test_target_is_not_an_input_of_the_method():
    split = make_split("post_reset", 9007)
    first = [s.test for _, s in zip(range(10), coverageml_steps(split, seed=1))]
    split.goal = np.zeros_like(split.goal)
    second = [s.test for _, s in zip(range(10), coverageml_steps(split, seed=1))]
    assert first == second


def test_every_candidate_is_simulated_once_and_all_time_is_counted():
    split = make_split("total", 9031)
    steps = list(coverageml_steps(split, seed=1))
    finished = [s.test for s in steps if s.finished]
    assert sorted(finished) == list(range(len(split.candidates)))
    assert np.isclose(steps[-1].clock, sum(s.time for s in steps))
    assert np.isclose(sum(s.time for s in steps if s.finished), split.candidates.time.sum())
    covered = np.any([s.coverage for s in steps], axis=0)
    assert (covered & split.goal).sum() >= needed(split.goal, 0.99)

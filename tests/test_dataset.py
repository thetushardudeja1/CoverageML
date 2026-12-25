"""Consistency of the published dataset."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from coverageml.data import MEASURES, configurations, line_presence, lines, load, read_runs

COUNTS = {("total", "development"): 1547, ("total", "evaluation"): 774,
          ("post_reset", "development"): 1548, ("post_reset", "evaluation"): 774}


@pytest.mark.parametrize("measure", MEASURES)
def test_runs(measure):
    table, coverage = read_runs(measure)
    assert len(table) == len(coverage) and coverage.shape[1] == len(lines()) == 999
    for (m, workload_set), count in COUNTS.items():
        if m == measure:
            assert (table.workload_set == workload_set).sum() == count
    assert not table.duplicated(["workload", "configuration", "input_divisor"]).any()
    assert set(table.outcome) == {"PASS", "FAIL", "TIMEOUT"}
    assert set(table.configuration) == set(configurations().index) and len(configurations()) == 18
    assert table.workload.nunique() == 49
    assert (table.runtime_s >= 0).all() and table.runtime_s.notna().all()


@pytest.mark.parametrize("measure", MEASURES)
def test_coverage(measure):
    table, coverage = read_runs(measure)
    passed = (table.outcome == "PASS").to_numpy()
    assert coverage[passed].any(axis=1).all()       # every passing run has coverage
    assert not coverage[~passed].any()              # failed runs contribute none
    presence = np.array([line_presence()[c] for c in table.configuration])
    assert not (coverage & ~presence).any()         # no hit on a line that the build does not contain


def test_inputs_of_a_test_are_charged_in_order():
    runs, tests = load("total", "all")
    key = {k: i for i, k in enumerate(zip(runs.workload, runs.configuration, runs.input_divisor))}
    for i in range(len(tests)):
        total = 0
        for divisor in (8, 4, 1):
            j = key.get((tests.workload[i], tests.configuration[i], divisor))
            if j is None:
                continue
            total += runs.time[j]
            if runs.passed[j] or runs.time[j] >= 60:
                break
        assert np.isclose(tests.time[i], total)
